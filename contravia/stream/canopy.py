"""Textured tree meshes shared by the streaming forest at player and street distances."""

from functools import cache
from pathlib import Path

import numpy as np

from contravia.rules.species import ACCENT
from contravia.rules.treegrammar import FORMS, _crown, meshes, skeleton

TILES = Path(__file__).with_name("tree_tiles")


class _Cards:
    """Curved, two-sided strips with the same leaf pattern on both faces."""

    def __init__(self):
        self.pos, self.uv, self.normal, self.indices = [], [], [], []

    def strip(self, rows, normals):
        start = len(self.pos)
        for k, ((a, b), normal) in enumerate(zip(rows, normals, strict=True)):
            v = 1 - k / (len(rows) - 1)
            self.pos.extend((a, b))
            self.uv.extend(((0, v), (1, v)))
            self.normal.extend((normal, normal))
            if k:
                j = start + 2 * k
                self.indices.extend((j - 2, j - 1, j, j, j - 1, j + 1))
        # Some renderers cull the back face even for alpha-tested materials.
        end = len(rows) - 1
        front = np.array(self.indices[-6 * end :]).reshape(-1, 3)
        self.indices.extend(front[:, ::-1].ravel())

    def geometry(self):
        return {
            "positions": np.asarray(self.pos, np.float32),
            "normals": np.asarray(self.normal, np.float32),
            "uvs": np.asarray(self.uv, np.float32),
            "indices": np.asarray(self.indices, np.uint32),
        }


@cache
def crowns(species, level, crown, variant):
    """Keep the original branch sites and frond lengths at both textured levels."""
    form = FORMS[species]
    cards = {"leaf": _Cards(), "accent": _Cards()}
    if form.palm:
        palm = form.palm
        top = np.array([form.lean, form.height + (2 if palm.crownshaft else 0), 0])
        count = {"full": palm.fronds, "sparse": palm.fronds // 2, "bare": 0}[crown]
        for k in range(count):
            angle = 2 * np.pi * k / count + 0.3
            along = np.array([np.cos(angle), 0, np.sin(angle)])
            side = np.array([-along[2], 0, along[0]])
            rise, droop = (palm.rise, palm.droop) if k % 2 == 0 else (palm.rise * 0.4, palm.droop * 1.25)
            rows, normals = [], []
            for t in np.linspace(0, 1, 5 if level == 0 else 3):
                y = (3 * rise + droop) * t - 2 * (rise + droop) * t * t
                mid = top + along * palm.length * t + (0, y, 0)
                rows.append((mid - side, mid + side))
                normal = np.array([0.0, palm.length, 0.0]) - along * (
                    3 * rise + droop - 4 * (rise + droop) * t
                )
                normals.append(normal / np.linalg.norm(normal))
            cards["leaf"].strip(rows, normals)
    else:
        for i, (centre, radii, role) in enumerate(_crown(skeleton(species, variant), level, crown)):
            part = cards["accent" if role == ACCENT else "leaf"]
            count = 4 if level == 0 else 3
            for k in range(count):
                angle = 2 * np.pi * k / count + i * 2.39996
                out = np.array([np.cos(angle), 0, np.sin(angle)])
                side = np.array([-out[2], 0, out[0]])
                rows, normals = [], []
                sections = ((-0.65, -0.55, 0.72), (0.93, 0.69, 0.83))
                if level == 0 and k % 2 == 0:
                    sections = (sections[0], (0.36, 0.34, 0.94), sections[1])
                for along, height, width in sections:
                    mid = out * along + (0, height + 0.18 * np.sin(i + k * 2.4), 0)
                    rows.append(
                        (centre + radii * (mid - side * width), centre + radii * (mid + side * width))
                    )
                    normals.append(out * 0.63 + (0, 0.78, 0))
                part.strip(rows, normals)
    return {part: grid.geometry() for part, grid in cards.items() if grid.indices}


@cache
def distant(species, crown, leaf, accent):
    """Merge a distant tree's tiny crown and trunk into a single instanced mesh."""
    from contravia.forest import linear

    pos, norm, color, indices = [], [], [], []
    offset = 0
    for part, geo in meshes(species, 2, crown, 0).items():
        rgb = geo["colors"]
        if part != "wood":
            pigment = np.array(leaf if part == "leaf" else accent) / 255.0
            lit = linear(rgb) * linear(pigment)
            rgb = np.where(lit <= 0.0031308, 12.92 * lit, 1.055 * lit ** (1 / 2.4) - 0.055)
        pos.append(geo["positions"])
        norm.append(geo["normals"])
        color.append(rgb)
        indices.append(geo["indices"] + offset)
        offset += len(rgb)
    return {
        "positions": np.concatenate(pos),
        "normals": np.concatenate(norm),
        "colors": np.concatenate(color).astype(np.float32),
        "indices": np.concatenate(indices),
    }


@cache
def group_count(species, variant, crown, part):
    """Count the moving leaf clusters or fronds represented by one near crown mesh."""
    palm = FORMS[species].palm
    if palm:
        return {"full": palm.fronds, "sparse": palm.fronds // 2, "bare": 0}[crown]
    return sum(
        (role == ACCENT) == (part == "accent") for _, _, role in _crown(skeleton(species, variant), 0, crown)
    )


@cache
def wood(species, crown, variant):
    """Project bark in metres and seat the flared foot below the tree's ground sample."""
    form = FORMS[species]
    geo = meshes(species, 0, crown, variant)["wood"]
    pos = geo["positions"].copy()
    norm = geo["normals"]
    foot = (abs(pos[:, 1]) < 0.02) & (np.linalg.norm(pos[:, ::2], axis=1) < form.radius * 1.6)
    pos[foot, 0] *= 1.25
    pos[foot, 2] *= 1.25
    pos[foot, 1] -= 0.16
    if form.palm:
        # The leaning stem has three straight sections. Unwrap each triangle across the seam.
        t = np.linspace(0, 1, 4)
        centre = np.interp(pos[:, 1], t * form.height, t**2 * form.lean)
        angle = np.arctan2(pos[:, 2], pos[:, 0] - centre).reshape(-1, 3) / (2 * np.pi)
        wrapped = np.ptp(angle, axis=1) > 0.5
        angle += wrapped[:, None] & (angle < 0)
        uv = np.column_stack((angle.ravel(), -pos[:, 1] / (4 * np.pi * form.radius)))
    else:
        u = np.where(abs(norm[:, 0]) > abs(norm[:, 2]), pos[:, 2], pos[:, 0])
        uv = np.column_stack((u, -pos[:, 1])) / 1.8
    # Keep the distinct green crownshaft and coconuts above a palm's trunk.
    cap = (
        np.repeat(pos.reshape(-1, 3, 3)[:, :, 1].mean(axis=1) >= form.height - 0.4, 3) if form.palm else None
    )

    def piece(mask):
        p = pos[mask]
        return {
            "positions": p,
            "normals": norm[mask],
            "colors": geo["colors"][mask],
            "uvs": uv[mask].astype(np.float32),
            "indices": np.arange(len(p), dtype=np.uint32),
        }

    return {"wood": piece(slice(None))} if cap is None else {"wood": piece(~cap), "cap": piece(cap)}


def palette(tint, tone):
    """Recover the seasonal sRGB hue from each linear tint for the shared leaf texture."""
    srgb = np.where(tint <= 0.0031308, 12.92 * tint, 1.055 * tint ** (1 / 2.4) - 0.055)
    return np.rint(255 * srgb / (0.85 + 0.3 * tone[:, None])).clip(0, 255).astype(np.uint8)


def material(engine, tile, rgb, moving, *, faded=False):
    """Upload each scanned tile and seasonal colour only when the forest first draws it."""
    from manifoldx.resources import StandardMaterial
    from manifoldx.textures import load_texture, texture_from_array
    from PIL import Image

    if tile in ("palm", "bark"):
        texture = load_texture(engine, TILES / (tile + ".jpg"))
    else:
        with Image.open(TILES / (tile + ".png")) as image:
            rgba = np.array(image)
        # 112 is the diffuse reference grey of the photographed, unlit leaf spray.
        rgba[:, :, :3] = np.clip(rgba[:, :, :1].astype(float) * np.asarray(rgb) / 112, 0, 255)
        texture = texture_from_array(engine, rgba)
    return StandardMaterial(
        "#ffffff", roughness=0.87, albedo_map=texture, faded=faded, sway=0.025 if moving else 0.0, sway_reach=2.5
    )
