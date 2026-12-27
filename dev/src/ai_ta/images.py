"""Images a student attaches to a tutor question: checked, scaled down, and sent to the local model only.

Nothing is copied or saved: the log keeps each image's name and checksum, never its content.
"""

from __future__ import annotations

import base64
import hashlib
import io
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

MAX_IMAGES = 3
MAX_SIDE = 1600    # pixels; a larger image is scaled down before it is sent
TYPES = (".png", ".jpg", ".jpeg", ".webp")


class ImageError(ValueError):
    """An image that cannot be sent; the message is for the student."""


@dataclass(frozen=True)
class Attachment:
    name: str
    data: bytes      # what the model gets
    sha256: str      # of the original file

    def base64(self) -> str:
        return base64.b64encode(self.data).decode("ascii")

    def record(self) -> dict[str, str]:
        return {"name": self.name, "sha256": self.sha256}


def shrink(raw: bytes, max_side: int = MAX_SIDE) -> bytes:
    """The image as JPEG, upright and at most max_side pixels long. Metadata such as a location is dropped."""
    with Image.open(io.BytesIO(raw)) as image:
        image = ImageOps.exif_transpose(image)
        image.thumbnail((max_side, max_side))
        if image.mode != "RGB":
            flat = Image.new("RGB", image.size, "white")   # transparent parts would turn black otherwise
            rgba = image.convert("RGBA")
            flat.paste(rgba, mask=rgba.getchannel("A"))
            image = flat
        out = io.BytesIO()
        image.save(out, format="JPEG", quality=90)
    return out.getvalue()


def load(paths: Iterable[str | Path]) -> list[Attachment]:
    paths = [Path(p) for p in paths]
    if len(paths) > MAX_IMAGES:
        raise ImageError(f"一次最多附 {MAX_IMAGES} 張圖片。")
    attached = []
    for path in paths:
        if path.suffix.lower() not in TYPES:
            raise ImageError(f"{path.name} 不是可以用的圖片格式（{'、'.join(t[1:] for t in TYPES)}）。")
        try:
            raw = path.read_bytes()
            attached.append(Attachment(path.name, shrink(raw), hashlib.sha256(raw).hexdigest()))
        except Exception as exc:   # Pillow raises several kinds of errors for broken files
            raise ImageError(f"{path.name} 打不開，可能不是圖片或檔案壞了。") from exc
    return attached
