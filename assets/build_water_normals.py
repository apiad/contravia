"""Bake two periodic wave-slope fields into one texture and its linear-filtered mip chain."""
from pathlib import Path
import sys
import numpy as np


def build(path):
    size = 512
    z, x = np.indices((size, size)) * (2 * np.pi / size)
    rng = np.random.default_rng(1287)
    channels = []
    for broad, fine in ((2, 18), (4, 29)):
        slope = np.zeros((2, size, size))
        for _ in range(32):
            kx, kz = rng.integers(-fine, fine + 1, 2)
            k = np.hypot(kx, kz)
            if k < broad:
                continue
            wave = np.cos(kx*x + kz*z + rng.uniform(0, 2*np.pi)) / k**1.65
            slope[0] += kx * wave
            slope[1] += kz * wave
        channels.extend(slope / (3.0 * slope.std()))
    pixel = np.clip(np.moveaxis(channels, 0, -1) * 0.5 + 0.5, 0, 1)
    levels = {}
    while True:
        n = len(pixel)
        stored = pixel.copy()
        rgb = stored[..., :3]
        stored[..., :3] = np.where(rgb <= .0031308, 12.92*rgb, 1.055*rgb**(1/2.4)-.055)
        levels[str(n)] = np.rint(stored*255).astype(np.uint8)
        if n == 1:
            break
        pixel = pixel.reshape(n//2, 2, n//2, 2, 4).mean(axis=(1, 3))
    np.savez_compressed(path, **levels)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
