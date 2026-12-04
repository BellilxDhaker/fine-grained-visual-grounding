"""Download helpers for the official dataset and COCO mask annotations."""

from __future__ import annotations

import inspect
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

KAGGLE_DATASET = "armelyara/refcoco-d"
KAGGLE_ROOT = "refcoco_degraded_benchmark"
COCO_ANNOTATIONS_URL = "https://images.cocodataset.org/annotations/annotations_trainval2014.zip"


def _kaggle_api():
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise ImportError("Downloading Kaggle files requires the 'data' extra.") from exc
    api = KaggleApi()
    api.authenticate()
    return api


def _list_file_names(api, prefix: str) -> list[str]:
    files = api.dataset_list_files(KAGGLE_DATASET).files
    return sorted(item.name for item in files if item.name.startswith(prefix))


def kaggle_file_names(prefix: str) -> list[str]:
    return _list_file_names(_kaggle_api(), prefix)


def _download_paths(destination: Path, name: str) -> list[Path]:
    target = destination.joinpath(*PurePosixPath(name).parts)
    return [target, target.with_name(f"{target.name}.zip")]


def _existing_path(destination: Path, name: str) -> Path | None:
    return next((path for path in _download_paths(destination, name) if path.is_file()), None)


def _download_file(api, name: str, destination: Path, supports_unzip: bool) -> None:
    kwargs: dict[str, Any] = {"path": str(destination), "force": True}
    if supports_unzip:
        kwargs["unzip"] = True
    api.dataset_download_file(KAGGLE_DATASET, name, **kwargs)


def download_kaggle_files(
    prefix: str,
    destination: str | Path,
    limit: int | None = None,
    resume: bool = True,
    retries: int = 3,
) -> list[Path]:
    if retries < 1:
        raise ValueError("retries must be at least 1.")
    api = _kaggle_api()
    target_dir = Path(destination)
    target_dir.mkdir(parents=True, exist_ok=True)
    names = _list_file_names(api, prefix)[:limit]
    supports_unzip = "unzip" in inspect.signature(api.dataset_download_file).parameters
    downloaded: list[Path] = []
    for name in names:
        existing = _existing_path(target_dir, name)
        if resume and existing is not None:
            downloaded.append(existing)
            continue
        last_error: Exception | None = None
        for attempt in range(retries):
            try:
                _download_file(api, name, target_dir, supports_unzip)
                break
            except Exception as exc:
                last_error = exc
                if attempt + 1 < retries:
                    time.sleep(2**attempt)
        else:
            raise RuntimeError(f"Failed to download {name} after {retries} attempts.") from last_error
        resolved = _existing_path(target_dir, name) or _download_paths(target_dir, name)[0]
        downloaded.append(resolved)
    return downloaded


def download_annotation_files(root: str | Path, resume: bool = True, retries: int = 3) -> list[Path]:
    destination = Path(root) / "datasets" / "raw" / "refcoco_d"
    return download_kaggle_files(
        f"{KAGGLE_ROOT}/annotations/",
        destination,
        resume=resume,
        retries=retries,
    )


def download_clean_images(
    root: str | Path,
    limit: int | None = None,
    resume: bool = True,
    retries: int = 3,
) -> list[Path]:
    destination = Path(root) / "datasets" / "raw" / "refcoco_d"
    return download_kaggle_files(
        f"{KAGGLE_ROOT}/images/clean/",
        destination,
        limit=limit,
        resume=resume,
        retries=retries,
    )


def download_coco_annotations(root: str | Path) -> Path:
    destination = Path(root) / "datasets" / "raw" / "coco"
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "annotations_trainval2014.zip"
    if not archive.is_file():
        urllib.request.urlretrieve(COCO_ANNOTATIONS_URL, archive)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extract("annotations/instances_train2014.json", destination)
    return destination / "annotations" / "instances_train2014.json"
