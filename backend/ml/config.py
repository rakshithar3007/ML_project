"""Dataset and ML pipeline configuration for Phase 2."""

from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_DIR = BACKEND_DIR.parent

# Load backend/.env if present without overriding explicit environment variables.
load_dotenv(BACKEND_DIR / ".env", override=False)


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration for dataset discovery, cleaning, splitting, and preprocessing."""

    dataset_dir: Path
    output_dir: Path
    image_size: int = 224
    train_ratio: float = 0.70
    validation_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42
    phash_threshold: int = 6

    @property
    def analysis_dir(self) -> Path:
        """Directory for EDA charts and cleaning/analysis reports."""
        return self.output_dir / "dataset_analysis"

    @property
    def splits_dir(self) -> Path:
        """Directory for generated CSV split manifests and class mapping."""
        return self.output_dir / "splits"

    def validate(self) -> None:
        """Validate configuration values and split ratios."""
        total_ratio = self.train_ratio + self.validation_ratio + self.test_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total_ratio:.4f} "
                f"(train={self.train_ratio}, val={self.validation_ratio}, test={self.test_ratio})."
            )
        if self.image_size <= 0:
            raise ValueError(f"IMAGE_SIZE must be positive, got {self.image_size}.")
        if not self.dataset_dir.exists():
            raise FileNotFoundError(
                f"DATASET_DIR does not exist: {self.dataset_dir}"
            )


def _resolve_path(raw_value: str | None, default_path: Path) -> Path:
    """Resolve a configured path relative to backend/ if not absolute."""
    if not raw_value:
        return default_path
    candidate = Path(raw_value)
    if not candidate.is_absolute():
        return (BACKEND_DIR / candidate).resolve()
    return candidate.resolve()


def get_dataset_config() -> DatasetConfig:
    """Load DatasetConfig from environment variables with safe defaults."""
    dataset_dir = _resolve_path(os.getenv("DATASET_DIR"), WORKSPACE_DIR)
    output_dir = _resolve_path(os.getenv("OUTPUT_DIR"), BACKEND_DIR / "artifacts")

    config = DatasetConfig(
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        image_size=int(os.getenv("IMAGE_SIZE", "224")),
        train_ratio=float(os.getenv("TRAIN_RATIO", "0.70")),
        validation_ratio=float(os.getenv("VALIDATION_RATIO", "0.15")),
        test_ratio=float(os.getenv("TEST_RATIO", "0.15")),
        random_seed=int(os.getenv("RANDOM_SEED", "42")),
        phash_threshold=int(os.getenv("PHASH_THRESHOLD", "6")),
    )
    config.validate()
    return config
