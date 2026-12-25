"""Dataset structure discovery and image validation utilities."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import yaml

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}


@dataclass
class DiscoveredSample:
    """Represents a single discovered image sample and its metadata."""

    image_path: Path
    class_name: str | None
    class_index: int | None
    source_split: str | None = None
    label_path: Path | None = None
    is_valid: bool = True
    error: str | None = None
    multi_class: bool = False
    image_format: str | None = None
    width: int | None = None
    height: int | None = None
    file_size_bytes: int = 0
    sha256: str | None = None
    phash: str | None = None


@dataclass
class DatasetDiscoveryResult:
    """Result of inspecting a dataset directory."""

    root_dir: Path
    dataset_format: str  # "yolo" or "class_folders"
    class_names: list[str]
    samples: list[DiscoveredSample]
    empty_class_folders: list[str]
    unsupported_files: list[Path]


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest for a file without loading it all into memory."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def inspect_image_file(file_path: Path) -> dict[str, Any]:
    """Validate an image file and extract format, dimensions, and hashes."""
    file_size = file_path.stat().st_size if file_path.exists() else 0
    try:
        with Image.open(file_path) as img:
            img.verify()
        with Image.open(file_path) as img:
            img = ImageOps.exif_transpose(img)
            img.load()
            width, height = img.size
            fmt = (img.format or file_path.suffix.lstrip(".")).upper()
            phash_val = str(imagehash.phash(img.convert("RGB")))
        return {
            "is_valid": True,
            "error": None,
            "image_format": fmt,
            "width": width,
            "height": height,
            "file_size_bytes": file_size,
            "sha256": compute_sha256(file_path),
            "phash": phash_val,
        }
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return {
            "is_valid": False,
            "error": f"{type(exc).__name__}: {exc}",
            "image_format": None,
            "width": None,
            "height": None,
            "file_size_bytes": file_size,
            "sha256": None,
            "phash": None,
        }


def _find_yolo_root(dataset_dir: Path) -> Path | None:
    """Locate a YOLO dataset root containing data.yaml."""
    direct_yaml = dataset_dir / "data.yaml"
    if direct_yaml.is_file():
        return dataset_dir
    for child in sorted(dataset_dir.iterdir()):
        if child.is_dir() and (child / "data.yaml").is_file():
            return child
    return None


def _parse_yolo_names(data_yaml: dict[str, Any]) -> list[str]:
    """Extract ordered class names from YOLO data.yaml."""
    raw_names = data_yaml.get("names")
    if isinstance(raw_names, list):
        return [str(name) for name in raw_names]
    if isinstance(raw_names, dict):
        return [str(raw_names[idx]) for idx in sorted(raw_names, key=lambda k: int(k))]
    raise ValueError("YOLO data.yaml does not contain a valid 'names' list or mapping.")


def _resolve_yolo_label(label_path: Path, class_names: list[str]) -> tuple[int | None, str | None, bool, str | None]:
    """Determine dominant class from a YOLO .txt label file."""
    if not label_path.is_file():
        return None, None, False, "Missing YOLO label file"

    lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return None, None, False, "Empty YOLO label file (unlabeled image)"

    parsed_boxes: list[tuple[int, float]] = []
    for line in lines:
        parts = line.split()
        if len(parts) < 5:
            continue
        cls_idx = int(float(parts[0]))
        area = float(parts[3]) * float(parts[4])
        parsed_boxes.append((cls_idx, area))

    if not parsed_boxes:
        return None, None, False, "Malformed YOLO label file"

    unique_classes = {cls_idx for cls_idx, _ in parsed_boxes}
    dominant_cls, _ = max(parsed_boxes, key=lambda item: item[1])
    if dominant_cls < 0 or dominant_cls >= len(class_names):
        return None, None, len(unique_classes) > 1, f"Class index {dominant_cls} out of range"

    return dominant_cls, class_names[dominant_cls], len(unique_classes) > 1, None


def _discover_yolo_dataset(root_dir: Path) -> DatasetDiscoveryResult:
    """Discover images and labels in a YOLO-formatted dataset."""
    with (root_dir / "data.yaml").open("r", encoding="utf-8") as handle:
        data_cfg = yaml.safe_load(handle) or {}
    class_names = _parse_yolo_names(data_cfg)

    samples: list[DiscoveredSample] = []
    unsupported_files: list[Path] = []
    seen_class_indices: set[int] = set()

    for split_name in ("train", "valid", "val", "test"):
        split_dir = root_dir / split_name
        images_dir = split_dir / "images"
        labels_dir = split_dir / "labels"
        if not images_dir.is_dir():
            continue

        for file_path in sorted(images_dir.iterdir()):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                unsupported_files.append(file_path)
                continue

            label_path = labels_dir / f"{file_path.stem}.txt"
            cls_idx, cls_name, multi_cls, lbl_err = _resolve_yolo_label(label_path, class_names)
            img_info = inspect_image_file(file_path)

            is_valid = bool(img_info["is_valid"]) and lbl_err is None
            error_msg = img_info["error"] or lbl_err
            if cls_idx is not None:
                seen_class_indices.add(cls_idx)

            samples.append(
                DiscoveredSample(
                    image_path=file_path.resolve(),
                    class_name=cls_name,
                    class_index=cls_idx,
                    source_split="valid" if split_name == "val" else split_name,
                    label_path=label_path.resolve() if label_path.exists() else None,
                    is_valid=is_valid,
                    error=error_msg,
                    multi_class=multi_cls,
                    image_format=img_info["image_format"],
                    width=img_info["width"],
                    height=img_info["height"],
                    file_size_bytes=img_info["file_size_bytes"],
                    sha256=img_info["sha256"],
                    phash=img_info["phash"],
                )
            )

    empty_classes = [
        name for idx, name in enumerate(class_names) if idx not in seen_class_indices
    ]
    return DatasetDiscoveryResult(
        root_dir=root_dir.resolve(),
        dataset_format="yolo",
        class_names=class_names,
        samples=samples,
        empty_class_folders=empty_classes,
        unsupported_files=unsupported_files,
    )


def _find_class_folder_root(dataset_dir: Path) -> Path:
    """Resolve the actual image-containing class-folder root."""
    ignored_dirs = {"backend", "client", "server", "shared", "drizzle", "patches", "node_modules", ".git", ".venv"}
    current = dataset_dir
    for _ in range(3):
        subdirs = [
            d for d in sorted(current.iterdir())
            if d.is_dir() and d.name not in ignored_dirs and not d.name.startswith(".")
        ]
        if not subdirs:
            break
        has_images_in_subdirs = any(
            any(f.is_file() and f.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS for f in sub.iterdir())
            for sub in subdirs
        )
        if has_images_in_subdirs or len(subdirs) > 1:
            return current
        current = subdirs[0]
    return current


def _discover_class_folder_dataset(dataset_dir: Path) -> DatasetDiscoveryResult:
    """Discover images organized into class-specific subdirectories."""
    root_dir = _find_class_folder_root(dataset_dir)
    ignored_dirs = {"backend", "client", "server", "shared", "drizzle", "patches", "node_modules", ".git", ".venv"}
    class_dirs = [
        d for d in sorted(root_dir.iterdir())
        if d.is_dir() and d.name not in ignored_dirs and not d.name.startswith(".")
    ]

    class_names = [d.name for d in class_dirs]
    samples: list[DiscoveredSample] = []
    empty_class_folders: list[str] = []
    unsupported_files: list[Path] = []

    for cls_idx, cls_dir in enumerate(class_dirs):
        files = [f for f in sorted(cls_dir.rglob("*")) if f.is_file()]
        valid_or_corrupt_found = False
        for file_path in files:
            if file_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                unsupported_files.append(file_path)
                continue
            valid_or_corrupt_found = True
            img_info = inspect_image_file(file_path)
            samples.append(
                DiscoveredSample(
                    image_path=file_path.resolve(),
                    class_name=cls_dir.name,
                    class_index=cls_idx,
                    source_split=None,
                    label_path=None,
                    is_valid=bool(img_info["is_valid"]),
                    error=img_info["error"],
                    multi_class=False,
                    image_format=img_info["image_format"],
                    width=img_info["width"],
                    height=img_info["height"],
                    file_size_bytes=img_info["file_size_bytes"],
                    sha256=img_info["sha256"],
                    phash=img_info["phash"],
                )
            )
        if not valid_or_corrupt_found:
            empty_class_folders.append(cls_dir.name)

    return DatasetDiscoveryResult(
        root_dir=root_dir.resolve(),
        dataset_format="class_folders",
        class_names=class_names,
        samples=samples,
        empty_class_folders=empty_class_folders,
        unsupported_files=unsupported_files,
    )


def discover_dataset(dataset_dir: Path) -> DatasetDiscoveryResult:
    """Automatically detect dataset layout (YOLO or class folders) and inspect all images."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    yolo_root = _find_yolo_root(dataset_dir)
    if yolo_root is not None:
        return _discover_yolo_dataset(yolo_root)
    return _discover_class_folder_dataset(dataset_dir)


def find_duplicates(
    samples: list[DiscoveredSample],
    phash_threshold: int = 6,
) -> dict[str, Any]:
    """Detect exact SHA-256 duplicates and perceptual-hash near-duplicates."""
    valid_samples = [s for s in samples if s.is_valid and s.sha256 and s.phash]

    sha_groups: dict[str, list[DiscoveredSample]] = {}
    for sample in valid_samples:
        sha_groups.setdefault(sample.sha256, []).append(sample)  # type: ignore[arg-type]

    exact_duplicate_groups: list[list[DiscoveredSample]] = [
        group for group in sha_groups.values() if len(group) > 1
    ]

    exact_pairs: list[dict[str, Any]] = []
    exact_pair_keys: set[tuple[str, str]] = set()
    for group in exact_duplicate_groups:
        primary = group[0]
        for dup in group[1:]:
            key = tuple(sorted((str(primary.image_path), str(dup.image_path))))
            exact_pair_keys.add(key)  # type: ignore[arg-type]
            exact_pairs.append(
                {
                    "duplicate_type": "exact_sha256",
                    "primary_path": str(primary.image_path),
                    "primary_class": primary.class_name,
                    "duplicate_path": str(dup.image_path),
                    "duplicate_class": dup.class_name,
                    "hamming_distance": 0,
                    "sha256": primary.sha256,
                }
            )

    near_pairs: list[dict[str, Any]] = []
    if len(valid_samples) > 1:
        hash_ints = np.array([int(s.phash, 16) for s in valid_samples], dtype=np.uint64)
        for idx in range(len(valid_samples) - 1):
            xor_vals = np.bitwise_xor(hash_ints[idx], hash_ints[idx + 1 :])
            # Fast 64-bit popcount via uint8 view
            byte_view = xor_vals.view(np.uint8).reshape(-1, 8)
            distances = np.unpackbits(byte_view, axis=1).sum(axis=1)
            matches = np.where(distances <= phash_threshold)[0]
            for offset in matches:
                jdx = idx + 1 + int(offset)
                s1 = valid_samples[idx]
                s2 = valid_samples[jdx]
                key = tuple(sorted((str(s1.image_path), str(s2.image_path))))
                if key in exact_pair_keys:
                    continue
                near_pairs.append(
                    {
                        "duplicate_type": "near_phash",
                        "primary_path": str(s1.image_path),
                        "primary_class": s1.class_name,
                        "duplicate_path": str(s2.image_path),
                        "duplicate_class": s2.class_name,
                        "hamming_distance": int(distances[offset]),
                        "sha256": "",
                    }
                )

    return {
        "exact_duplicate_groups": exact_duplicate_groups,
        "exact_pairs": exact_pairs,
        "near_pairs": near_pairs,
        "all_pairs": exact_pairs + near_pairs,
    }
