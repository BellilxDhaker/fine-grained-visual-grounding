"""Dataset access and integrity validation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from fvg.schemas import SampleRecord

from .split import SplitDefinition


def load_image(path: str | Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class DatasetValidation:
    sample_count: int
    valid_sample_count: int
    issues: list[str] = field(default_factory=list)
    image_checksums: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict:
        return {
            "sample_count": self.sample_count,
            "valid_sample_count": self.valid_sample_count,
            "issue_count": len(self.issues),
            "issues": self.issues,
            "image_checksums": self.image_checksums,
        }


@dataclass(frozen=True)
class RefCOCODDataset:
    records: list[SampleRecord]
    root: Path

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self):
        return iter(self.records)

    def __getitem__(self, index: int) -> SampleRecord:
        return self.records[index]

    def subset(self, sample_ids: set[str] | list[str]) -> RefCOCODDataset:
        selected = set(sample_ids)
        return RefCOCODDataset([record for record in self.records if record.sample_id in selected], self.root)

    def for_split(self, split: SplitDefinition, part: str = "test") -> RefCOCODDataset:
        if part == "dev":
            return self.subset(split.dev_sample_ids)
        if part == "test":
            return self.subset(split.test_sample_ids)
        raise ValueError("part must be 'dev' or 'test'.")

    def image_path(self, record: SampleRecord) -> Path:
        path = Path(record.image_path)
        return path if path.is_absolute() else self.root / path

    def load_image(self, record: SampleRecord) -> Image.Image:
        return load_image(self.image_path(record))

    def load_mask(self, record: SampleRecord) -> Image.Image | None:
        if not record.target_mask_path:
            return None
        path = Path(record.target_mask_path)
        path = path if path.is_absolute() else self.root / path
        with Image.open(path) as image:
            return image.convert("L")

    def validate(self, check_images: bool = True, checksum: bool = False) -> DatasetValidation:
        issues = []
        checksums = {}
        valid = 0
        for record in self.records:
            record_ok = True
            if not record.sample_id:
                issues.append("Record has an empty sample_id.")
                record_ok = False
            if len(record.target_box) != 4:
                issues.append(f"{record.sample_id}: target_box must contain four values.")
                record_ok = False
            if record.image_width <= 0 or record.image_height <= 0:
                issues.append(f"{record.sample_id}: image dimensions must be positive.")
                record_ok = False
            path = self.image_path(record)
            if not path.is_file():
                issues.append(f"{record.sample_id}: missing image {path}")
                record_ok = False
            elif check_images:
                try:
                    with Image.open(path) as image:
                        width, height = image.size
                except OSError as exc:
                    issues.append(f"{record.sample_id}: unreadable image {path}: {exc}")
                    record_ok = False
                else:
                    if (width, height) != (record.image_width, record.image_height):
                        issues.append(
                            f"{record.sample_id}: image size {(width, height)} does not match "
                            f"{(record.image_width, record.image_height)}."
                        )
                        record_ok = False
                if checksum:
                    checksums[record.sample_id] = sha256_file(path)
            if record_ok:
                valid += 1
        return DatasetValidation(len(self.records), valid, issues, checksums)
