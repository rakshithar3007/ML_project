"""PyTorch image preprocessing pipelines compatible with EfficientNet-B0."""

from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transforms(image_size: int = 224) -> transforms.Compose:
    """Return training transformations with light augmentation and ImageNet normalization."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.15,
                hue=0.05,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transforms(image_size: int = 224) -> transforms.Compose:
    """Return deterministic validation/testing transformations for EfficientNet-B0."""
    resize_size = int(round(image_size * 256 / 224))
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_transforms(split: str, image_size: int = 224) -> transforms.Compose:
    """Select the appropriate preprocessing pipeline for a dataset split."""
    normalized_split = split.strip().lower()
    if normalized_split == "train":
        return get_train_transforms(image_size=image_size)
    if normalized_split in {"val", "valid", "validation", "test"}:
        return get_eval_transforms(image_size=image_size)
    raise ValueError(f"Unsupported split '{split}'. Expected 'train', 'val', or 'test'.")
