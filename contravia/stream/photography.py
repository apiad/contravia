"""Persist an admitted native frame in the player's existing album format."""

import os
from tempfile import NamedTemporaryFile

from PIL import Image

from contravia.album import Album


def save(provinces, place_id, game_time, image):
    """Publish the PNG first, then make the collection entry visible to readers."""
    width, height, bgra, pixels = image
    mode = "BGRA" if bgra else "RGBA"
    photo = Image.frombytes("RGBA", (width, height), pixels, "raw", mode).convert("RGB")
    album = Album.load(provinces)
    target = album.photo_path(place_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".png", delete=False) as stream:
        temporary = stream.name
        try:
            photo.save(stream, format="PNG")
            stream.close()
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    album.add(place_id, game_time, "")
    return album
