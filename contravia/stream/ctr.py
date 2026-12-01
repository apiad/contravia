"""The .ctr terrain file: one grid, a pyramid of it, cut into 100 km blocks and stored as residuals.

The format was written and measured for the terrain spike; this is the same layout, with the standard
library's zstd instead of the command:

    0      4096   header (magic, version, flags, origin mm, step mm, rows, cols, levels, block size,
                   index offset, entry count, entry size, index crc)
    4096   ...    block index: one 48-byte entry per block-level (level, codec, flags, bx, bz, row0,
                   col0, rows, cols, offset, compressed size, raw size, crc32)
    ...           zstd frames, one per block-level, each a decodable chunk

A chunk, after zstd:

    u32 rows, u32 cols, u32 mask length, u32 escape bitmap length, u32 escape count, u32 residual count,
    u32 class length, u8 kind (0 residual against the parent, 1 absolute), u8 has class, u8 has minority,
    u8 pad
    then the land mask (RLE: the value bit, then LEB128 run lengths), the escape bitmap (one bit per
    stored cell), int8 residuals (one per stored cell), int16 escapes (one per set bit), and one uint8
    class per stored cell, at every level the file carries: the cover class of the ground, so a far node
    colours itself without reading the finest level. A minority byte follows the class when the file has
    them: the second class of the cell in its high nibble (index into `cover.CLASSES` plus one) and its
    share in the low nibble, so a node blends the two tones instead of stepping between them. A version 1
    chunk has no minority; its pad byte is zero, which reads as `has minority = 0`.

The land mask of a level is the cells of that level whose height is above zero; the sea is not stored.
A residual is h(level) - parent((r >> 1, c >> 1)), the parent cell repeated 2 x 2, so the decoder
rebuilds a level walking down from the top. Heights are decimetres, as int16.
"""

from __future__ import annotations

import itertools
import mmap
import struct
import zlib
from collections import OrderedDict
from compression import zstd
from pathlib import Path
from threading import Lock

import numpy as np

HDR = 4096
BLOCK_M = 100_000.0
CODEC_RAW, CODEC_ZSTD = 0, 1
KIND_RESIDUAL, KIND_ABSOLUTE = 0, 1
ENTRY = struct.Struct("<BBHIIIIIIQIII")  # 48 bytes
MAGIC = b"CTR1\0\0\0\0"
VERSION = 2  # 1 had no minority class byte
CHUNK = struct.Struct("<7I BBBB")  # 32 bytes
HEADER = struct.Struct("<8sIIqqIIIIIIIIIII")
LEVEL = 19  # the zstd level the pack writes at: one run, not a frame


# ---------------------------------------------------------------- varints and masks

def varint(n: int, out: bytearray) -> None:
    """Append n as a LEB128 varint."""
    while n >= 0x80:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)


def mask_rle(bits: np.ndarray) -> bytes:
    """The land mask, row-major: the first value bit, then alternating LEB128 run lengths."""
    flat = np.asarray(bits, bool).ravel()
    out = bytearray([1 if flat[0] else 0])
    edges = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    bounds = np.concatenate(([0], edges, [flat.size]))
    for a, b in itertools.pairwise(bounds):
        varint(int(b - a), out)
    return bytes(out)


def mask_unrle(data: bytes, n: int) -> np.ndarray:
    """The inverse of mask_rle: n bits."""
    bits = np.empty(n, bool)
    value, i, k = data[0], 1, 0
    while k < n:
        shift, run = 0, 0
        while True:
            b = data[i]
            i += 1
            run |= (b & 0x7F) << shift
            if not b & 0x80:
                break
            shift += 7
        bits[k:k + run] = bool(value)
        k += run
        value ^= 1
    return bits


# ---------------------------------------------------------------- grid arithmetic

def level_dims(rows: int, cols: int, level: int) -> tuple[int, int]:
    """The rows and columns of a level of the pyramid."""
    return rows >> level, cols >> level


def block_range(cells: int, cell: float, b: int) -> tuple[int, int]:
    """The cells of one 100 km block along an axis: [floor(b*B/cell), floor((b+1)*B/cell))."""
    return int(b * BLOCK_M // cell), int((b + 1) * BLOCK_M // cell)


def block_count(cells: int, cell: float) -> int:
    """How many blocks of side BLOCK_M this level spans along one axis."""
    return max(1, int(np.ceil(cells * cell / BLOCK_M - 1e-9)))


def block_of(cell: int, cell_m: float) -> int:
    """The block a cell belongs to: the largest b with floor(b*B/cell_m) <= cell."""
    return max(0, int(np.ceil((cell + 1) * cell_m / BLOCK_M)) - 1)


# ---------------------------------------------------------------- chunks

def build_chunk(h: np.ndarray, mask: np.ndarray, parent: np.ndarray | None, cls: np.ndarray | None,
                top: bool, minor: np.ndarray | None = None) -> bytes:
    """One block-level: residual against the parent (or absolute at the top), class and minority class."""
    rows, cols = h.shape
    land = h[mask]
    if top:
        kind = KIND_ABSOLUTE
        res8, bitmap, esc = land.astype("<i2").tobytes(), b"", np.zeros(0, np.int16)
    else:
        kind = KIND_RESIDUAL
        residual = land.astype(np.int32) - parent[mask]
        residual = np.clip(residual, -32768, 32767).astype(np.int16)
        r8 = np.clip(residual, -127, 127).astype(np.int8)
        esc = residual[residual != r8]
        bits = residual != r8
        bitmap = np.packbits(bits, bitorder="little").tobytes() if esc.size else b""
        res8 = r8.tobytes()
    cls_b = cls.astype(np.uint8).tobytes() if cls is not None else b""
    minor_b = minor.astype(np.uint8).tobytes() if minor is not None else b""
    rle = mask_rle(mask)
    head = CHUNK.pack(rows, cols, len(rle), len(bitmap), len(esc), len(land), len(cls_b),
                      kind, 1 if cls is not None else 0, 1 if minor is not None else 0, 0)
    return head + rle + bitmap + res8 + esc.astype("<i2").tobytes() + cls_b + minor_b


def parse_chunk(buf: bytes | memoryview) -> dict:
    """The fields of one chunk, without its parent: mask, residuals, class and minority class."""
    (rows, cols, mask_len, bitmap_len, esc_count, res_count, class_len, kind, has_class,
     has_minor, _) = CHUNK.unpack_from(buf, 0)
    o = CHUNK.size
    n = rows * cols
    mask = mask_unrle(buf[o:o + mask_len], n)
    o += mask_len
    bitmap = np.unpackbits(np.frombuffer(buf, np.uint8, bitmap_len, o), bitorder="little")[:res_count]
    o += bitmap_len
    if kind == KIND_ABSOLUTE:
        res = np.frombuffer(buf, "<i2", res_count, o).astype(np.int16)
        o += 2 * res_count
    else:
        res = np.frombuffer(buf, np.int8, res_count, o).astype(np.int16)
        o += res_count
        if esc_count:
            esc = np.frombuffer(buf, "<i2", esc_count, o)
            o += 2 * esc_count
            res[bitmap.astype(bool)] = esc
    cls = np.frombuffer(buf, np.uint8, class_len, o).copy() if has_class else None
    o += class_len
    minor = np.frombuffer(buf, np.uint8, class_len, o).copy() if has_minor else None
    return {"rows": rows, "cols": cols, "mask": mask, "kind": kind, "res": res, "cls": cls,
            "minor": minor}


# ---------------------------------------------------------------- writer

class Writer:
    """Write a pyramid to a .ctr file: mips[0] the finest, mips[-1] the absolute top."""

    def __init__(self, origin: tuple[float, float], step: float, mips: list[np.ndarray],
                 classes: list[np.ndarray] | None = None,
                 minors: list[np.ndarray] | None = None):
        if not mips:
            raise ValueError("a .ctr needs at least one level")
        if classes is not None and len(classes) != len(mips):
            raise ValueError(f"{len(classes)} class levels for {len(mips)} height levels")
        if minors is not None and (classes is None or len(minors) != len(mips)):
            raise ValueError(f"{0 if minors is None else len(minors)} minority levels for {len(mips)} height levels")
        self.origin = (float(origin[0]), float(origin[1]))
        self.step = float(step)
        self.mips = [np.asarray(m, np.int16) for m in mips]
        self.classes = [np.asarray(c, np.uint8) for c in classes] if classes is not None else None
        self.minors = [np.asarray(c, np.uint8) for c in minors] if minors is not None else None
        self.rows, self.cols = self.mips[0].shape
        self.nlevels = len(self.mips)

    def geometry(self) -> list[tuple[int, int, int, int, int, int, int]]:
        """Every block-level the file holds, in row-major order."""
        out = []
        for level in range(self.nlevels):
            rows, cols = level_dims(self.rows, self.cols, level)
            cell = self.step * (1 << level)
            nbx, nbz = block_count(cols, cell), block_count(rows, cell)
            for bz in range(nbz):
                r0, r1 = block_range(rows, cell, bz)
                r1 = min(r1, rows)
                for bx in range(nbx):
                    c0, c1 = block_range(cols, cell, bx)
                    c1 = min(c1, cols)
                    out.append((level, bx, bz, r0, c0, r1 - r0, c1 - c0))
        return out

    def block(self, level: int, r0: int, c0: int, nr: int, nc: int):
        """The heights, mask, parent window, class and minority class of one block-level."""
        h = np.asarray(self.mips[level][r0:r0 + nr, c0:c0 + nc], np.int16)
        mask = h > 0
        top = level == self.nlevels - 1
        parent = None
        if not top:
            pr0, pc0 = r0 >> 1, c0 >> 1
            pr1, pc1 = (r0 + nr + 1) >> 1, (c0 + nc + 1) >> 1
            par = np.asarray(self.mips[level + 1][pr0:pr1, pc0:pc1], np.int16)
            pi = np.minimum((np.arange(r0, r0 + nr) >> 1) - pr0, par.shape[0] - 1)
            pj = np.minimum((np.arange(c0, c0 + nc) >> 1) - pc0, par.shape[1] - 1)
            parent = par[np.ix_(pi, pj)]
        cls = None
        if self.classes is not None:
            cls = np.asarray(self.classes[level][r0:r0 + nr, c0:c0 + nc])[mask]
        minor = None
        if self.minors is not None:
            minor = np.asarray(self.minors[level][r0:r0 + nr, c0:c0 + nc])[mask]
        return h, mask, parent, cls, minor, top

    def run(self, path: str | Path, jobs: int = 4) -> dict:
        """Write the file; returns sizes per level and the total in bytes."""
        from concurrent.futures import ThreadPoolExecutor

        geo = self.geometry()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        entries, stats = [], {}
        with open(path, "wb") as f, ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            f.write(b"\0" * (HDR + ENTRY.size * len(geo)))
            queue = []

            def emit(item):
                future, (level, bx, bz, r0, c0, nr, nc), raw = item
                blob = future.result()
                offset = f.tell()
                f.write(blob)
                entries.append((level, bx, bz, r0, c0, nr, nc, offset, len(blob), raw,
                                zlib.crc32(blob) & 0xFFFFFFFF))
                s = stats.setdefault(level, [0, 0, 0])
                s[0] += raw
                s[1] += len(blob)
                s[2] += 1

            for level, bx, bz, r0, c0, nr, nc in geo:
                h, mask, parent, cls, minor, top = self.block(level, r0, c0, nr, nc)
                chunk = build_chunk(h, mask, parent, cls, top, minor)
                queue.append((pool.submit(zstd.compress, chunk, LEVEL), (level, bx, bz, r0, c0, nr, nc),
                              len(chunk)))
                if len(queue) >= jobs:
                    emit(queue.pop(0))
            for item in queue:
                emit(item)
            data_end = f.tell()
            index = b"".join(ENTRY.pack(level, CODEC_ZSTD, 0, bx, bz, r0, c0, nr, nc, offset, csize, raw, crc)
                             for level, bx, bz, r0, c0, nr, nc, offset, csize, raw, crc in entries)
            f.seek(HDR)
            f.write(index)
            head = HEADER.pack(MAGIC, VERSION, 1 if self.classes is not None else 0,
                               round(self.origin[0] * 1000), round(self.origin[1] * 1000),
                               round(self.step * 1000), self.rows, self.cols, self.nlevels,
                               int(BLOCK_M), HDR, len(entries), ENTRY.size,
                               zlib.crc32(index) & 0xFFFFFFFF, 0, 0)
            f.seek(0)
            f.write(head)
        return {"bytes": data_end, "levels": self.nlevels, "rows": self.rows, "cols": self.cols,
                "step": self.step, "origin": self.origin, "chunks": len(entries),
                "per_level": {level: {"raw": s[0], "bytes": s[1], "chunks": s[2]} for level, s in stats.items()}}


# ---------------------------------------------------------------- reader

class Entry:
    """One block-level of the index."""

    __slots__ = (
        "bx",
        "bz",
        "codec",
        "col0",
        "cols",
        "crc",
        "csize",
        "flags",
        "level",
        "offset",
        "row0",
        "rows",
        "usize",
    )

    def __init__(self, fields):
        (self.level, self.codec, self.flags, self.bx, self.bz, self.row0, self.col0, self.rows,
         self.cols, self.offset, self.csize, self.usize, self.crc) = fields


class Store:
    """A .ctr file, mmapped: its header, its index and a bounded cache of decoded blocks.

    A block is decoded whole when a window touches it: the format stores 100 km blocks, so a height
    query near the car decodes one block of about 2.4 MB at 90 m. The cache keeps `cache_bytes` of
    them, least recently used out, so driving along a coast does not decode the same block twice.
    """

    def __init__(self, path: str | Path, cache_bytes: int = 48 << 20):
        self.path = Path(path)
        self.f = open(self.path, "rb")  # noqa: SIM115 — the mmap below needs the open file to outlive it
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        (magic, version, flags, ox_mm, oz_mm, step_mm, rows, cols, nlevels, block_m, index_offset,
         index_count, entry_size, index_crc, _, _) = HEADER.unpack_from(self.mm, 0)
        if magic != MAGIC:
            raise ValueError(f"{path}: not a .ctr file")
        if version not in (1, VERSION):
            raise ValueError(f"{path}: .ctr version {version}, expected 1 or {VERSION}")
        if entry_size != ENTRY.size:
            raise ValueError(f"{path}: index entry is {entry_size} bytes, expected {ENTRY.size}")
        index = self.mm[index_offset:index_offset + index_count * entry_size]
        if zlib.crc32(index) & 0xFFFFFFFF != index_crc:
            raise ValueError(f"{path}: index crc mismatch")
        self.version, self.flags = version, flags
        self.ox, self.oz = ox_mm / 1000.0, oz_mm / 1000.0
        self.step, self.rows, self.cols = step_mm / 1000.0, rows, cols
        self.nlevels, self.block_m = nlevels, block_m
        self.index = {}
        for k in range(index_count):
            e = Entry(ENTRY.unpack_from(index, k * entry_size))
            self.index[(e.level, e.bx, e.bz)] = e
        self.cache_bytes = int(cache_bytes)
        self._cache: OrderedDict = OrderedDict()
        self._cache_lock = Lock()
        self._bytes = 0
        self.decoded = 0
        self.decode_s = 0.0

    def close(self) -> None:
        self.clear()
        self.mm.close()
        self.f.close()

    def dims(self, level: int) -> tuple[int, int]:
        """The rows and columns of a level."""
        return self.rows >> level, self.cols >> level

    def block_count(self, level: int) -> tuple[int, int]:
        """The blocks along x and z at a level."""
        rows, cols = self.dims(level)
        cell = self.step * (1 << level)
        return block_count(cols, cell), block_count(rows, cell)

    def clear(self) -> None:
        """Drop every decoded block."""
        with self._cache_lock:
            self._cache.clear()
            self._bytes = 0

    def _keep(self, key, block) -> None:
        """Put a decoded block in the cache, evicting the least recently used past the byte budget."""
        self._cache[key] = block
        self._cache.move_to_end(key)
        self._bytes += _size(block)
        while self._bytes > self.cache_bytes and len(self._cache) > 1:
            _, old = self._cache.popitem(last=False)
            self._bytes -= _size(old)

    def decode(self, level: int, bx: int, bz: int) -> dict:
        """The heights, mask and class of one block-level, decoded once and cached."""
        key = (level, bx, bz)
        with self._cache_lock:
            block = self._cache.get(key)
            if block is not None:
                self._cache.move_to_end(key)
                return block
        e = self.index.get(key)
        if e is None:
            raise KeyError(f"no block-level {key}")
        import time

        t0 = time.perf_counter()
        blob = self.mm[e.offset:e.offset + e.csize]
        if zlib.crc32(blob) & 0xFFFFFFFF != e.crc:
            raise ValueError(f"chunk {key}: crc mismatch")
        buf = zstd.decompress(blob) if e.codec == CODEC_ZSTD else bytes(blob)
        c = parse_chunk(buf)
        h = self._reconstruct(e, c)
        rows, cols = c["rows"], c["cols"]
        cls = None
        if c["cls"] is not None:  # one class per stored cell, put back where the land is
            flat = np.zeros(rows * cols, np.uint8)
            flat[c["mask"]] = c["cls"]
            cls = flat.reshape(rows, cols)
        minor = None
        if c["minor"] is not None:  # the second class and its share, likewise
            flat = np.zeros(rows * cols, np.uint8)
            flat[c["mask"]] = c["minor"]
            minor = flat.reshape(rows, cols)
        block = {"h": h, "mask": c["mask"].reshape(rows, cols), "cls": cls, "minor": minor,
                 "row0": e.row0, "col0": e.col0}
        with self._cache_lock:
            self.decoded += 1
            self.decode_s += time.perf_counter() - t0
            existing = self._cache.get(key)
            if existing is not None:
                self._cache.move_to_end(key)
                return existing
            self._keep(key, block)
        return block

    def _reconstruct(self, e: Entry, c: dict) -> np.ndarray:
        """The heights of a chunk, its parent's window repeated 2 x 2 under it."""
        rows, cols = c["rows"], c["cols"]
        mask, res = c["mask"], c["res"]
        if c["kind"] == KIND_ABSOLUTE:
            h = np.zeros(rows * cols, np.int16)
            h[mask] = res
            return h.reshape(rows, cols)
        pr0, pc0 = e.row0 >> 1, e.col0 >> 1
        pr1, pc1 = (e.row0 + rows + 1) >> 1, (e.col0 + cols + 1) >> 1
        parent = self.window(e.level + 1, pr0, pc0, pr1, pc1)
        pi = np.minimum((np.arange(e.row0, e.row0 + rows) >> 1) - pr0, parent.shape[0] - 1)
        pj = np.minimum((np.arange(e.col0, e.col0 + cols) >> 1) - pc0, parent.shape[1] - 1)
        h = parent[np.ix_(pi, pj)].reshape(-1).copy()
        h[~mask] = 0
        h[mask] += res
        return h.reshape(rows, cols)

    def window(self, level: int, r0: int, c0: int, r1: int, c1: int) -> np.ndarray:
        """Heights of a level over a cell window, stitched from the blocks that cover it."""
        rows, cols = self.dims(level)
        r0, c0 = max(0, r0), max(0, c0)
        r1, c1 = min(rows, r1), min(cols, c1)
        out = np.zeros((r1 - r0, c1 - c0), np.int16)
        cell = self.step * (1 << level)
        bx0, bx1 = block_of(c0, cell), block_of(c1 - 1, cell)
        bz0, bz1 = block_of(r0, cell), block_of(r1 - 1, cell)
        for bz in range(bz0, bz1 + 1):
            for bx in range(bx0, bx1 + 1):
                b = self.decode(level, bx, bz)
                br, bc = b["row0"], b["col0"]
                rr0, rr1 = max(r0, br), min(r1, br + b["h"].shape[0])
                cc0, cc1 = max(c0, bc), min(c1, bc + b["h"].shape[1])
                out[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = \
                    b["h"][rr0 - br:rr1 - br, cc0 - bc:cc1 - bc]
        return out

    def classes(self, level: int, r0: int, c0: int, r1: int, c1: int) -> np.ndarray:
        """Cover classes of a level over a cell window; 0 where the file carries none or the cell is sea."""
        rows, cols = self.dims(level)
        r0, c0 = max(0, r0), max(0, c0)
        r1, c1 = min(rows, r1), min(cols, c1)
        out = np.zeros((r1 - r0, c1 - c0), np.uint8)
        if not self.flags & 1 or r1 <= r0 or c1 <= c0:
            return out
        cell = self.step * (1 << level)
        bx0, bx1 = block_of(c0, cell), block_of(c1 - 1, cell)
        bz0, bz1 = block_of(r0, cell), block_of(r1 - 1, cell)
        for bz in range(bz0, bz1 + 1):
            for bx in range(bx0, bx1 + 1):
                b = self.decode(level, bx, bz)
                if b["cls"] is None:
                    continue
                br, bc = b["row0"], b["col0"]
                rr0, rr1 = max(r0, br), min(r1, br + b["cls"].shape[0])
                cc0, cc1 = max(c0, bc), min(c1, bc + b["cls"].shape[1])
                out[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = \
                    b["cls"][rr0 - br:rr1 - br, cc0 - bc:cc1 - bc]
        return out


    def minority(self, level: int, r0: int, c0: int, r1: int, c1: int) -> np.ndarray:
        """The minority class bytes of a level over a cell window; 0 where the cell has one class only."""
        rows, cols = self.dims(level)
        r0, c0 = max(0, r0), max(0, c0)
        r1, c1 = min(rows, r1), min(cols, c1)
        out = np.zeros((r1 - r0, c1 - c0), np.uint8)
        if not self.flags & 1 or r1 <= r0 or c1 <= c0:
            return out
        cell = self.step * (1 << level)
        bx0, bx1 = block_of(c0, cell), block_of(c1 - 1, cell)
        bz0, bz1 = block_of(r0, cell), block_of(r1 - 1, cell)
        for bz in range(bz0, bz1 + 1):
            for bx in range(bx0, bx1 + 1):
                b = self.decode(level, bx, bz)
                if b["minor"] is None:
                    continue
                br, bc = b["row0"], b["col0"]
                rr0, rr1 = max(r0, br), min(r1, br + b["minor"].shape[0])
                cc0, cc1 = max(c0, bc), min(c1, bc + b["minor"].shape[1])
                out[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = \
                    b["minor"][rr0 - br:rr1 - br, cc0 - bc:cc1 - bc]
        return out


def _size(block: dict) -> int:
    """The bytes a decoded block holds, for the cache's budget."""
    return (block["h"].nbytes + block["mask"].nbytes
            + (0 if block["cls"] is None else block["cls"].nbytes)
            + (0 if block.get("minor") is None else block["minor"].nbytes))
