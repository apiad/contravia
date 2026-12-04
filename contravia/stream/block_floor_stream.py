"""Upgrade resident terrain cells with block floors independently of coverage."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from manifoldx.streaming import QuadStreamer, _pack_native_cell


class FloorBuilder:
    """One paint worker shared by the terrain streamers for the current pack."""

    def __init__(self):
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stream-block-floor")
        self.job = None
        self.builds = self.build_ms = 0

    def submit(self, owner, node, build, side):
        if self.job is not None and not self.job[2].done():
            return False
        self.job = owner, node, self._pool.submit(self._build, node, build, side)
        return True

    def _build(self, node, build, side):
        started = perf_counter()
        try:
            return _pack_native_cell(build, node, None, False, False, None, side)
        finally:
            self.builds += 1
            self.build_ms += (perf_counter() - started) * 1000

    def close(self):
        self._pool.shutdown(cancel_futures=True)


class FloorUpgrades:
    """Stage a replacement for the same key and retain its old GPU mesh until receipt."""

    def __init__(self, stream, worker, build):
        self.stream, self.worker, self.build = stream, worker, build
        self.complete = set()
        self.staged = None
        self.publishing = None
        self.published = 0

    def focus(self):
        stream = self.stream
        if stream._still is None:
            return
        self.complete.intersection_update(stream._ready)
        if self.publishing is not None:
            node, draw = self.publishing
            if node in stream._results:
                return
            self.publishing = None
            if stream._drawn.get(node) is draw or (
                node in stream._fading and stream._fading[node][0] is draw
            ):
                self.complete.add(node)
                self.published += 1
            elif node in stream._invalid:
                raise RuntimeError(f"could not publish terrain floor for {node}")
        candidates = set(stream._drawn) & stream._selected
        candidates.difference_update(stream._fading, stream._fade_staged, stream._results, self.complete)
        candidates = {key for key in candidates if key[0] <= 1 and stream._drawn[key] is not None}

        if self.staged is not None:
            node, cell, upload = self.staged
            if node not in candidates:
                self.cancel()
            elif stream._fade_receipt is None:
                self._upload(node, cell, upload)
            return

        job = self.worker.job
        if job is not None:
            owner, node, future = job
            if not future.done():
                return
            self.worker.job = None
            if owner is self and node in candidates:
                cell = future.result()
                if cell is None:
                    self.complete.add(node)
                else:
                    self._upload(node, cell, {})
                return

        if candidates:
            x, z, height = stream._still[:3]
            node = min(candidates, key=lambda key: (stream._distance(key, x, z, height), key))
            side = None if stream._baked is None else stream._box(node)[2]
            self.worker.submit(self, node, self.build, side)

    def _upload(self, node, cell, upload):
        stream = self.stream
        old_cell, old_upload = stream._ready[node], stream._gpu[node]
        old_draw = stream._drawn[node]
        stream._ready[node] = cell
        if upload:
            stream._gpu[node] = upload
        else:
            del stream._gpu[node]
        accepted = False
        try:
            if not stream._on_gpu(node):
                stream._upload(node, stream.upload_bytes_per_frame)
            if stream._on_gpu(node) and stream._fade_receipt is None:
                # The cut and visibility are unchanged. Publish a full-opacity
                # mesh at the resident key using the streamer's receipt path.
                stream._held_versions[node] = old_cell, old_upload, old_draw
                crossfade, stream.crossfade = stream.crossfade, None
                try:
                    x, z, _ = stream._box(node)
                    super(QuadStreamer, stream)._draw(node, (x, 0.0, z))
                    accepted = stream._drawn.get(node) is not old_draw
                finally:
                    stream.crossfade = crossfade
                if not accepted:
                    stream._held_versions.pop(node, None)
        finally:
            if accepted:
                self.publishing = node, stream._drawn[node]
                self.staged = None
            else:
                upload = stream._gpu.get(node)
                stream._ready[node], stream._gpu[node] = old_cell, old_upload
                if node in stream._invalid:
                    self.staged = None
                    raise RuntimeError(f"could not stage terrain floor for {node}")
                self.staged = node, cell, upload

    def cancel(self):
        job = self.worker.job
        if job is not None and job[0] is self:
            job[2].cancel()
            self.worker.job = None if job[2].done() else (None, job[1], job[2])
        if self.staged is not None:
            _, _, upload = self.staged
            for identity in (upload or {}).get("ids", ()):
                self.stream._native.stream_retire(identity)
            self.staged = None
