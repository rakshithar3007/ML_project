"""Reusable PyTorch Dataset and DataLoader builders for E-Waste Vision."""

import csv
import json
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps, UnidentifiedImageError
import torch
from torch.utils.data import DataLoader, Dataset

from ml.preprocessing import get_transforms


class EWasteClassificationDataset(Dataset):
    """Lazy-loading PyTorch Dataset backed by a CSV split manifest."""

    def __init__(
        self,
        manifest_path: Path | str,
        class_mapping_path: Path | str | None = None,
        transform: Callable | None = None,
        image_size: int = 224,
    ) -> None:
        """Initialize dataset metadata without loading images into RAM."""
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Manifest file not found: {self.manifest_path}")

        self.class_to_idx: dict[str, int] | None = None
        if class_mapping_path is not None:
            mapping_file = Path(class_mapping_path)
            if not mapping_file.is_file():
                raise FileNotFoundError(f"Class mapping file not found: {mapping_file}")
            mapping_data = json.loads(mapping_file.read_text(encoding="utf-8"))
            self.class_to_idx = {
                str(k): int(v) for k, v in mapping_data["class_to_idx"].items()
            }

        self.samples: list[tuple[Path, int, str]] = []
        split_name = "val"
        with self.manifest_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                img_path = Path(row["image_path"])
                cls_name = row["class_name"]
                cls_idx = int(row["class_index"])
                split_name = row.get("split", split_name)
                if self.class_to_idx is not None:
                    expected_idx = self.class_to_idx.get(cls_name)
                    if expected_idx is None or expected_idx != cls_idx:
                        raise ValueError(
                            f"Class mapping mismatch for '{cls_name}': "
                            f"manifest={cls_idx}, mapping={expected_idx}"
                        )
                self.samples.append((img_path, cls_idx, cls_name))

        self.split = split_name
        self.transform = transform or get_transforms(split=self.split, image_size=image_size)

    def __len__(self) -> int:
        """Return total number of samples in this split."""
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Load a single image from disk, apply transforms, and return (tensor, label)."""
        img_path, label, _ = self.samples[index]
        try:
            with Image.open(img_path) as img:
                rgb_image = ImageOps.exif_transpose(img).convert("RGB")
        except (FileNotFoundError, UnidentifiedImageError, OSError) as exc:
            raise RuntimeError(f"Failed to load image '{img_path}': {exc}") from exc

        tensor = self.transform(rgb_image)
        return tensor, label


def create_dataloaders(
    splits_dir: Path | str,
    batch_size: int = 32,
    num_workers: int = 0,
    image_size: int = 224,
) -> dict[str, DataLoader]:
    """Build DataLoaders for train, val, and test manifests."""
    base_dir = Path(splits_dir)
    mapping_path = base_dir / "class_mapping.json"

    loaders: dict[str, DataLoader] = {}
    for split_name, filename, shuffle in (
        ("train", "train_manifest.csv", True),
        ("val", "val_manifest.csv", False),
        ("test", "test_manifest.csv", False),
    ):
        manifest_file = base_dir / filename
        dataset = EWasteClassificationDataset(
            manifest_path=manifest_file,
            class_mapping_path=mapping_path,
            image_size=image_size,
        )
        loaders[split_name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders
