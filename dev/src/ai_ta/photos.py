"""Example photos from a local dataset folder, shown to the student under a hint. The model never gets them.

The folder is set with ``AI_TA_PHOTO_DIR`` (several are joined with the path separator); without it the feature is
off. Everything about the dataset is read from the folder when it is needed - names, variants and label classes - so
this file, which is public, says nothing about any dataset. Expected layout, as labelme writes it::

    <folder>/<variant>/image/<name>.<ext>      <folder>/<variant>/label/<name>.json   {"shapes": [{"label": ...}]}

A photo is shown when its name appears in the question or the hint, or when the hint asks for a class with a tag,
``[[photo: <class>]]``. A tag is an instruction to this program: the student never sees it.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

from .images import shrink

MAX_PHOTOS = 4
SHOWN_SIDE = 900
TYPES = {"." + t for t in ("png", "jpg", "jpeg", "webp", "bmp")}
PLAIN_FOLDERS = {"image", "images"}
LABEL_FOLDERS = ("label", "labels")
# With any backticks around it: the 9B model sometimes writes the tag as code, and would leave them behind.
TAG = re.compile(r"`*\[\[\s*photo\s*[:：]?\s*([^\[\]\n]*?)\s*\]\]`*", re.IGNORECASE)
_WORD = re.compile(r"[A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)*")


@dataclass(frozen=True)
class Photo:
    name: str
    variant: str                       # the folders between the root and the file, without "image"
    path: Path
    labels: Counter = field(default_factory=Counter, compare=False)

    def caption(self) -> str:
        found = "、".join(f"{label} ×{n}" for label, n in sorted(self.labels.items()))
        return " · ".join(part for part in (self.name, self.variant, found) if part)


@dataclass
class Selection:
    photos: list[Photo]
    notes: list[str]


def strip_tags(text: str) -> str:
    """The text without photo tags; a line that held only tags goes too."""
    if not TAG.search(text):
        return text
    kept = [TAG.sub("", line).rstrip() for line in text.splitlines() if not TAG.search(line) or TAG.sub("", line).strip()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def _label_file(image: Path) -> Path | None:
    folders = [image.parent, *(image.parent.parent / name for name in LABEL_FOLDERS)]
    return next((f for folder in folders if (f := folder / f"{image.stem}.json").is_file()), None)


def _labels(image: Path) -> Counter:
    path = _label_file(image)
    if path is None:
        return Counter()
    try:
        shapes = json.loads(path.read_text(encoding="utf-8")).get("shapes") or []
        return Counter(str(shape["label"]) for shape in shapes if shape.get("label"))
    except (OSError, ValueError, AttributeError, TypeError, KeyError):
        return Counter()    # an unreadable label file: the photo can still be shown by name


class PhotoLibrary:
    def __init__(self, folders: list[Path]) -> None:
        self.by_name: dict[str, list[Photo]] = {}
        self.by_label: dict[str, list[Photo]] = {}
        for root in folders:
            root = root.resolve()
            for path in sorted(root.rglob("*")):
                # resolve() again: a link that leads out of the folder is not followed
                if path.suffix.lower() in TYPES and path.is_file() and path.resolve().is_relative_to(root):
                    variant = "/".join(p for p in path.relative_to(root).parts[:-1] if p.lower() not in PLAIN_FOLDERS)
                    photo = Photo(path.stem, variant, path, _labels(path))
                    self.by_name.setdefault(path.stem.lower(), []).append(photo)
                    for label in photo.labels:
                        self.by_label.setdefault(label.lower(), []).append(photo)

    @property
    def labels(self) -> list[str]:
        return sorted(self.by_label)

    def _named(self, text: str) -> list[Photo]:
        """Photos the text names. A variant written in the text, such as a folder name, narrows them down."""
        words = _WORD.findall(text)
        lower = {word.lower() for word in words}
        found: list[Photo] = []
        for word in words:
            # A name of only letters or only digits would match ordinary words and numbers.
            if not (re.search(r"\d", word) and re.search(r"[A-Za-z]", word)):
                continue
            photos = self.by_name.get(word.lower(), [])
            asked = [p for p in photos if any(part.lower() in lower for part in p.variant.split("/") if part)]
            found += [p for p in asked or photos if p not in found]
        return found

    def _example(self, label: str, question: str, used: list[Photo]) -> Photo | None:
        """A photo with that label. The same question gives the same photo; one with no other label comes first."""
        photos = [p for p in self.by_label.get(label.lower(), []) if p not in used]
        clear = [p for p in photos if len(p.labels) == 1] or photos
        seed = int.from_bytes(hashlib.sha256(question.encode("utf-8")).digest()[:8], "big")
        return clear[seed % len(clear)] if clear else None

    def select(self, question: str, reply: str) -> Selection:
        photos = self._named(question)
        photos += [p for p in self._named(strip_tags(reply)) if p not in photos]
        notes = []
        for label in TAG.findall(reply):
            photo = self._example(label, question, photos)
            if photo:
                photos.append(photo)
            else:
                notes.append(f"找不到「{label}」的範例照片。")
        if len(photos) > MAX_PHOTOS:
            notes.append(f"還有 {len(photos) - MAX_PHOTOS} 張沒有列出（一次最多 {MAX_PHOTOS} 張）。")
        return Selection(photos[:MAX_PHOTOS], notes)


def from_environment() -> PhotoLibrary | None:
    """The library of ``AI_TA_PHOTO_DIR``, or None when it is unset or holds no photos."""
    folders = [Path(p).expanduser() for p in os.environ.get("AI_TA_PHOTO_DIR", "").split(os.pathsep) if p.strip()]
    library = PhotoLibrary([f for f in folders if f.is_dir()])
    return library if library.by_name else None


def figures(selection: Selection) -> str:
    """The photos as HTML with their data inside, so the web page never serves the dataset folder."""
    items = []
    for photo in selection.photos:
        try:
            data = base64.b64encode(shrink(photo.path.read_bytes(), SHOWN_SIDE)).decode("ascii")
        except Exception:   # noqa: BLE001 - Pillow raises several kinds of errors for broken files
            selection.notes.append(f"{photo.name} 打不開，沒有顯示。")
            continue
        caption = escape(photo.caption())
        items.append(f'<figure style="margin:0;flex:1 1 220px;max-width:460px"><img alt="{caption}" '
                     f'src="data:image/jpeg;base64,{data}" style="width:100%;border-radius:8px">'
                     f'<figcaption style="font-size:0.85em">{caption}</figcaption></figure>')
    notes = "".join(f'<p style="font-size:0.85em">{escape(note)}</p>' for note in selection.notes)
    return f'<div style="display:flex;flex-wrap:wrap;gap:12px">{"".join(items)}</div>{notes}'
