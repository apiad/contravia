"""Pack the four CC0 Poly Haven ground scans into offline, linear-filtered mipmaps.

Supply the 1k JPG diffuse, OpenGL normal and roughness downloads in one folder
per asset, named diffuse.jpg, normal.jpg and roughness.jpg respectively.
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image

NAMES = ("forest_floor", "sparse_grass", "brown_mud_02", "damp_beach_sand")


def linear(v):
    return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)


def srgb(v):
    return np.where(v <= .0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - .055)


def read(folder, name, mode):
    with Image.open(folder / (name + ".jpg")) as image:
        return np.asarray(image.convert(mode).resize((512, 512), Image.Resampling.LANCZOS)) / 255


def build(source, destination):
    paint, relief = [], []
    for name in NAMES:
        folder = source / name
        color = linear(read(folder, "diffuse", "RGB"))
        scale = np.maximum(color.mean(axis=(0, 1)), 1e-6)
        modulation = np.clip(.42 * color / scale, .055, 1)
        paint.append(np.dstack((modulation, np.ones((512, 512)))))
        relief.append(np.dstack((read(folder, "normal", "RGB"), read(folder, "roughness", "L"))))
    pixels = np.array(paint + relief, np.float32)
    levels = {}
    while True:
        size = pixels.shape[1]
        stored = pixels.copy()
        stored[..., :3] = srgb(stored[..., :3])
        levels[str(size)] = np.rint(255 * np.clip(stored, 0, 1)).astype(np.uint8)
        if size == 1:
            break
        pixels = pixels.reshape(8, size // 2, 2, size // 2, 2, 4).mean(axis=(2, 4))
    np.savez_compressed(destination, **levels)


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
