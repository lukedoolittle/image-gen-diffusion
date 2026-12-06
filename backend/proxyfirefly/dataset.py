"""Find training images and the captions that go with them.

A dataset is a folder of pictures. Captions live in a sidecar text file
(`bowl.png` + `bowl.txt`) or in `metadata.jsonl` lines of
`{"file_name": "bowl.png", "text": "..."}`. When both exist, the jsonl wins.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass
class Sample:
    path: Path
    caption: str
    width: int
    height: int


@dataclass
class DatasetReport:
    images: int = 0
    captions: int = 0
    missing_captions: list[str] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    samples: list[Sample] = field(default_factory=list)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.images > 0 and not self.missing_captions and not self.unreadable

    def public(self) -> dict:
        return {
            "ok": self.ok,
            "images": self.images,
            "captions": self.captions,
            "missing_captions": self.missing_captions,
            "unreadable": self.unreadable,
            "warnings": self.warnings,
            "error": self.error,
        }


def inspect_dataset(folder: Path) -> DatasetReport:
    report = DatasetReport()
    if not folder.exists():
        report.error = "That folder does not exist yet."
        return report
    if not folder.is_dir():
        report.error = "The dataset path is not a folder."
        return report

    metadata = folder / "metadata.jsonl"
    if metadata.is_file():
        samples, missing, unreadable = _from_metadata(folder, metadata)
        report.warnings.append("Using metadata.jsonl. Sidecar .txt captions are ignored.")
    else:
        samples, missing, unreadable = _from_sidecars(folder)

    report.samples = samples
    report.images = len(samples) + len(missing) + len(unreadable)
    report.captions = len(samples)
    report.missing_captions = missing
    report.unreadable = unreadable

    if report.images == 0:
        report.error = "No images in that folder. Add png, jpg, or webp files."
        return report
    if len(samples) < 8:
        report.warnings.append(
            f"Only {len(samples)} captioned image{'s' if len(samples) != 1 else ''}. "
            "A style LoRA usually wants 15 to 40."
        )
    small = [sample.path.name for sample in samples if min(sample.width, sample.height) < 256]
    if small:
        report.warnings.append(
            f"{len(small)} image{'s are' if len(small) != 1 else ' is'} under 256 px on the short side "
            "and will be upscaled during training."
        )
    return report


def _from_sidecars(folder: Path) -> tuple[list[Sample], list[str], list[str]]:
    samples: list[Sample] = []
    missing: list[str] = []
    unreadable: list[str] = []
    images = sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    for path in images:
        caption_path = path.with_suffix(".txt")
        if not caption_path.is_file():
            missing.append(path.name)
            continue
        caption = caption_path.read_text(encoding="utf-8").strip()
        if not caption:
            missing.append(path.name)
            continue
        opened = _open_image(path)
        if opened is None:
            unreadable.append(path.name)
            continue
        width, height = opened
        samples.append(Sample(path=path, caption=caption, width=width, height=height))
    return samples, missing, unreadable


def _from_metadata(folder: Path, metadata: Path) -> tuple[list[Sample], list[str], list[str]]:
    samples: list[Sample] = []
    missing: list[str] = []
    unreadable: list[str] = []
    root = folder.resolve()
    for line_number, line in enumerate(metadata.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            file_name = str(item["file_name"])
            caption = str(item["text"]).strip()
        except (json.JSONDecodeError, KeyError, TypeError):
            unreadable.append(f"metadata.jsonl:{line_number}")
            continue
        if not caption:
            missing.append(file_name)
            continue
        candidate = (folder / file_name).resolve()
        if candidate != root and root not in candidate.parents:
            unreadable.append(file_name)
            continue
        if not candidate.is_file():
            missing.append(file_name)
            continue
        opened = _open_image(candidate)
        if opened is None:
            unreadable.append(file_name)
            continue
        width, height = opened
        samples.append(Sample(path=candidate, caption=caption, width=width, height=height))
    return samples, missing, unreadable


def _open_image(path: Path) -> tuple[int, int] | None:
    try:
        with Image.open(path) as image:
            image.load()
            return image.size
    except Exception:
        return None
