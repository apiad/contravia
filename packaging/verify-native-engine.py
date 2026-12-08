#!/usr/bin/env python3
"""Verify the reviewed Linux candidate before installing it alongside the game wheel."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    wheel = parser.parse_args().wheel
    pin = json.loads(Path(__file__).with_name("native-engine-wheel.json").read_text())
    expected = pin["wheel"]
    if wheel.name != expected["name"]:
        parser.error(f"expected wheel {expected['name']}, got {wheel.name}")
    try:
        with wheel.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as error:
        parser.error(str(error))
    if digest != expected["sha256"]:
        parser.error(f"SHA-256 mismatch: expected {expected['sha256']}, got {digest}")
    print(f"Verified ManifoldX {pin['engine']['commit']}: 1 wheel")


if __name__ == "__main__":
    main()
