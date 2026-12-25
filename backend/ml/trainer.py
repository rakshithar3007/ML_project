"""Two-stage transfer learning trainer for EfficientNet-B0."""

from collections import Counter
from contextlib import nullcontext
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from ml.dataset import EWasteClassificationDataset
from ml.model import (
    MODEL_ARCHITECTURE,
    build_efficientnet_b0,
    freeze_backbone,
    resolve_device,
    unfreeze_backbone,
)


@dataclass
class TrainingConfig:
    """Configuration for two-stage EfficientNet-B0 transfer learning."""

    batch_size: int = 16
    stage_a_epochs: int = 5
    stage_a_lr: float = 1e-3
    stage_b_epochs: int = 20
    stage_b_backbone_lr: float = 1e-4
    stage_b_head_lr: float = 5e-4
    early_stopping_patience: int = 5
    weight_decay: float = 1e-4
    dropout_p: float = 0.2
    use_class_weights: bool = True
    random_seed: int = 42
    image_size: int = 224
    num_workers: int = 0
    device: str = "auto"


def set_reproducible_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(
    manifest_path: Path,
    num_classes: int,
) -> tuple[torch.Tensor, dict[int, int]]:
    """Compute balanced inverse-frequency class weights from the training manifest only."""
    counts: Counter[int] = Counter()
    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            counts[int(row["class_index"])] += 1

    total = sum(counts.values())
    raw_weights = []
    for idx in range(num_classes):
        cnt = counts.get(idx, 1)
        raw_weights.append(total / (num_classes * cnt))

    weights_tensor = torch.tensor(raw_weights, dtype=torch.float32)
    weights_tensor = weights_tensor / weights_tensor.mean()
    return weights_tensor, dict(sorted(counts.items()))


def _save_training_plots(history: list[dict[str, Any]], output_dir: Path) -> None:
    """Generate loss_curve.png and accuracy_curve.png from measured epoch metrics."""
    if not history:
        return

    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_accuracy"] * 100.0 for row in history]
    val_acc = [row["val_accuracy"] * 100.0 for row in history]

    # Loss curve
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, train_loss, marker="o", label="Train Loss", color="#2980b9")
    ax.plot(epochs, val_loss, marker="s", label="Validation Loss", color="#e74c3c")
    ax.set_title("EfficientNet-B0 Training & Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png", dpi=150)
    plt.close(fig)

    # Accuracy curve
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, train_acc, marker="o", label="Train Accuracy (%)", color="#27ae60")
    ax.plot(epochs, val_acc, marker="s", label="Validation Accuracy (%)", color="#8e44ad")
    ax.set_title("EfficientNet-B0 Training & Validation Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_curve.png", dpi=150)
    plt.close(fig)


def _save_history_csv(history: list[dict[str, Any]], csv_path: Path) -> None:
    """Write training history to CSV."""
    fieldnames = [
        "epoch",
        "stage",
        "train_loss",
        "val_loss",
        "train_accuracy",
        "val_accuracy",
        "learning_rate",
        "epoch_duration_sec",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


class EfficientNetTrainer:
    """Manages two-stage transfer learning, checkpointing, and monitoring."""

    def __init__(
        self,
        config: TrainingConfig,
        splits_dir: Path,
        models_dir: Path,
        training_artifacts_dir: Path,
        pretrained: bool = True,
    ) -> None:
        self.config = config
        self.splits_dir = Path(splits_dir)
        self.models_dir = Path(models_dir)
        self.training_artifacts_dir = Path(training_artifacts_dir)
        self.pretrained = pretrained

        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.training_artifacts_dir.mkdir(parents=True, exist_ok=True)

        set_reproducible_seed(config.random_seed)
        self.device = resolve_device(config.device)
        self.use_amp = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None

        mapping_path = self.splits_dir / "class_mapping.json"
        if not mapping_path.is_file():
            raise FileNotFoundError(f"Phase 2 class_mapping.json not found: {mapping_path}")
        self.class_mapping: dict[str, Any] = json.loads(mapping_path.read_text(encoding="utf-8"))
        self.num_classes = int(self.class_mapping["num_classes"])

        train_manifest = self.splits_dir / "train_manifest.csv"
        val_manifest = self.splits_dir / "val_manifest.csv"
        if not train_manifest.is_file() or not val_manifest.is_file():
            raise FileNotFoundError("Phase 2 train_manifest.csv or val_manifest.csv is missing.")

        self.train_dataset = EWasteClassificationDataset(
            manifest_path=train_manifest,
            class_mapping_path=mapping_path,
            image_size=config.image_size,
        )
        self.val_dataset = EWasteClassificationDataset(
            manifest_path=val_manifest,
            class_mapping_path=mapping_path,
            image_size=config.image_size,
        )

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=self.device.type == "cuda",
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=self.device.type == "cuda",
        )

        if config.use_class_weights:
            class_weights, train_counts = compute_class_weights(train_manifest, self.num_classes)
            self.class_weights_list = [round(float(w), 4) for w in class_weights]
            self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(self.device))
            self.imbalance_strategy = "class_weighted_cross_entropy_from_train_set"
        else:
            self.class_weights_list = []
            self.criterion = nn.CrossEntropyLoss()
            self.imbalance_strategy = "standard_cross_entropy"

        self.model = build_efficientnet_b0(
            num_classes=self.num_classes,
            pretrained=self.pretrained,
            dropout_p=config.dropout_p,
            device=self.device,
        )

        # Save static metadata alongside checkpoints
        (self.models_dir / "class_mapping.json").write_text(
            json.dumps(self.class_mapping, indent=2), encoding="utf-8"
        )
        (self.models_dir / "model_config.json").write_text(
            json.dumps(
                {
                    "model_architecture": MODEL_ARCHITECTURE,
                    "num_classes": self.num_classes,
                    "image_size": config.image_size,
                    "pretrained": self.pretrained,
                    "imbalance_strategy": self.imbalance_strategy,
                    "class_weights": self.class_weights_list,
                    "training_config": asdict(config),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def _run_one_epoch(
        self,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> tuple[float, float]:
        """Run one training or validation epoch with AMP and CUDA OOM protection."""
        is_train = optimizer is not None
        self.model.train(is_train)

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        grad_ctx = nullcontext() if is_train else torch.inference_mode()
        amp_ctx = (
            torch.amp.autocast("cuda")
            if self.use_amp
            else nullcontext()
        )

        try:
            with grad_ctx:
                for images, labels in loader:
                    images = images.to(self.device, non_blocking=True)
                    labels = labels.to(self.device, non_blocking=True)

                    if is_train and optimizer is not None:
                        optimizer.zero_grad(set_to_none=True)

                    with amp_ctx:
                        outputs = self.model(images)
                        loss = self.criterion(outputs, labels)

                    if is_train and optimizer is not None:
                        if self.scaler is not None:
                            self.scaler.scale(loss).backward()
                            self.scaler.step(optimizer)
                            self.scaler.update()
                        else:
                            loss.backward()
                            optimizer.step()

                    batch_size = labels.size(0)
                    total_loss += float(loss.item()) * batch_size
                    preds = outputs.argmax(dim=1)
                    total_correct += int((preds == labels).sum().item())
                    total_samples += batch_size
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and self.device.type == "cuda":
                torch.cuda.empty_cache()
                raise RuntimeError(
                    f"CUDA out of memory at batch_size={self.config.batch_size}. "
                    "Please re-run with a smaller --batch-size (e.g., 8 or 4)."
                ) from exc
            raise

        avg_loss = total_loss / max(total_samples, 1)
        avg_acc = total_correct / max(total_samples, 1)
        return avg_loss, avg_acc

    def _save_checkpoint(
        self,
        path: Path,
        stage: str,
        stage_epoch: int,
        global_epoch: int,
        optimizer: torch.optim.Optimizer,
        scheduler: ReduceLROnPlateau,
        best_val_acc: float,
        best_val_loss: float,
        history: list[dict[str, Any]],
    ) -> None:
        """Persist model, optimizer, scheduler, and training metadata."""
        payload = {
            "model_architecture": MODEL_ARCHITECTURE,
            "stage": stage,
            "stage_epoch": stage_epoch,
            "global_epoch": global_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_acc": best_val_acc,
            "best_val_loss": best_val_loss,
            "class_mapping": self.class_mapping,
            "training_config": asdict(self.config),
            "history": history,
        }
        torch.save(payload, path)

    def fit(self, resume: bool = False) -> dict[str, Any]:
        """Execute Stage A (feature extraction) and Stage B (fine-tuning)."""
        overall_start = time.perf_counter()
        history: list[dict[str, Any]] = []
        best_val_acc = -1.0
        best_val_loss = float("inf")
        start_stage = "stage_a"
        start_stage_epoch = 1
        global_epoch = 0
        resume_ckpt: dict[str, Any] | None = None

        last_ckpt_path = self.models_dir / "last_checkpoint.pth"
        best_ckpt_path = self.models_dir / "best_model.pth"

        if resume:
            if not last_ckpt_path.is_file():
                raise FileNotFoundError(f"Cannot resume: {last_ckpt_path} does not exist.")
            resume_ckpt = torch.load(last_ckpt_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(resume_ckpt["model_state_dict"])
            history = list(resume_ckpt.get("history", []))
            best_val_acc = float(resume_ckpt.get("best_val_acc", -1.0))
            best_val_loss = float(resume_ckpt.get("best_val_loss", float("inf")))
            global_epoch = int(resume_ckpt.get("global_epoch", 0))
            ckpt_stage = resume_ckpt.get("stage", "stage_a")
            ckpt_stage_epoch = int(resume_ckpt.get("stage_epoch", 0))

            if ckpt_stage == "stage_a" and ckpt_stage_epoch < self.config.stage_a_epochs:
                start_stage = "stage_a"
                start_stage_epoch = ckpt_stage_epoch + 1
            elif ckpt_stage == "stage_a":
                start_stage = "stage_b"
                start_stage_epoch = 1
                resume_ckpt = None  # Transitioning to Stage B uses fresh optimizer/scheduler
            else:
                start_stage = "stage_b"
                start_stage_epoch = ckpt_stage_epoch + 1

            print(
                f"Resuming training from global_epoch={global_epoch} "
                f"({start_stage}, epoch {start_stage_epoch})."
            )

        print(
            f"Training on device={self.device} (AMP={self.use_amp}), "
            f"batch_size={self.config.batch_size}, classes={self.num_classes}, "
            f"train={len(self.train_dataset)}, val={len(self.val_dataset)}, "
            f"imbalance_strategy={self.imbalance_strategy}"
        )

        # ---------------- Stage A: Feature Extraction ----------------
        if start_stage == "stage_a" and self.config.stage_a_epochs > 0:
            print(
                f"\n--- Stage A: Feature Extraction "
                f"(epochs {start_stage_epoch}..{self.config.stage_a_epochs}, lr={self.config.stage_a_lr}) ---"
            )
            freeze_backbone(self.model)
            optimizer_a = AdamW(
                self.model.classifier.parameters(),
                lr=self.config.stage_a_lr,
                weight_decay=self.config.weight_decay,
            )
            scheduler_a = ReduceLROnPlateau(optimizer_a, mode="min", factor=0.5, patience=2)

            if resume_ckpt is not None and resume_ckpt.get("stage") == "stage_a":
                optimizer_a.load_state_dict(resume_ckpt["optimizer_state_dict"])
                scheduler_a.load_state_dict(resume_ckpt["scheduler_state_dict"])
                resume_ckpt = None

            for stage_ep in range(start_stage_epoch, self.config.stage_a_epochs + 1):
                global_epoch += 1
                ep_start = time.perf_counter()
                train_loss, train_acc = self._run_one_epoch(self.train_loader, optimizer_a)
                val_loss, val_acc = self._run_one_epoch(self.val_loader, optimizer=None)
                scheduler_a.step(val_loss)
                ep_dur = time.perf_counter() - ep_start
                lr_now = float(optimizer_a.param_groups[0]["lr"])

                history.append(
                    {
                        "epoch": global_epoch,
                        "stage": "stage_a",
                        "train_loss": round(train_loss, 4),
                        "val_loss": round(val_loss, 4),
                        "train_accuracy": round(train_acc, 4),
                        "val_accuracy": round(val_acc, 4),
                        "learning_rate": lr_now,
                        "epoch_duration_sec": round(ep_dur, 2),
                    }
                )

                improved = (val_acc > best_val_acc) or (
                    abs(val_acc - best_val_acc) < 1e-9 and val_loss < best_val_loss
                )
                if improved:
                    best_val_acc = val_acc
                    best_val_loss = val_loss
                    self._save_checkpoint(
                        best_ckpt_path,
                        "stage_a",
                        stage_ep,
                        global_epoch,
                        optimizer_a,
                        scheduler_a,
                        best_val_acc,
                        best_val_loss,
                        history,
                    )

                self._save_checkpoint(
                    last_ckpt_path,
                    "stage_a",
                    stage_ep,
                    global_epoch,
                    optimizer_a,
                    scheduler_a,
                    best_val_acc,
                    best_val_loss,
                    history,
                )
                print(
                    f"[Stage A {stage_ep}/{self.config.stage_a_epochs} | Ep {global_epoch}] "
                    f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                    f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | lr={lr_now:.6f} ({ep_dur:.1f}s)"
                )

            start_stage_epoch = 1

        # ---------------- Stage B: Fine-Tuning ----------------
        if self.config.stage_b_epochs > 0 and start_stage_epoch <= self.config.stage_b_epochs:
            print(
                f"\n--- Stage B: Fine-Tuning "
                f"(epochs {start_stage_epoch}..{self.config.stage_b_epochs}, "
                f"backbone_lr={self.config.stage_b_backbone_lr}, head_lr={self.config.stage_b_head_lr}) ---"
            )
            unfreeze_backbone(self.model)
            optimizer_b = AdamW(
                [
                    {"params": self.model.features.parameters(), "lr": self.config.stage_b_backbone_lr},
                    {"params": self.model.classifier.parameters(), "lr": self.config.stage_b_head_lr},
                ],
                weight_decay=self.config.weight_decay,
            )
            scheduler_b = ReduceLROnPlateau(optimizer_b, mode="min", factor=0.5, patience=2)

            if resume_ckpt is not None and resume_ckpt.get("stage") == "stage_b":
                optimizer_b.load_state_dict(resume_ckpt["optimizer_state_dict"])
                scheduler_b.load_state_dict(resume_ckpt["scheduler_state_dict"])

            no_improve_epochs = 0
            for stage_ep in range(start_stage_epoch, self.config.stage_b_epochs + 1):
                global_epoch += 1
                ep_start = time.perf_counter()
                train_loss, train_acc = self._run_one_epoch(self.train_loader, optimizer_b)
                val_loss, val_acc = self._run_one_epoch(self.val_loader, optimizer=None)
                scheduler_b.step(val_loss)
                ep_dur = time.perf_counter() - ep_start
                lr_now = float(optimizer_b.param_groups[0]["lr"])

                history.append(
                    {
                        "epoch": global_epoch,
                        "stage": "stage_b",
                        "train_loss": round(train_loss, 4),
                        "val_loss": round(val_loss, 4),
                        "train_accuracy": round(train_acc, 4),
                        "val_accuracy": round(val_acc, 4),
                        "learning_rate": lr_now,
                        "epoch_duration_sec": round(ep_dur, 2),
                    }
                )

                improved = (val_acc > best_val_acc) or (
                    abs(val_acc - best_val_acc) < 1e-9 and val_loss < best_val_loss
                )
                if improved:
                    best_val_acc = val_acc
                    best_val_loss = val_loss
                    no_improve_epochs = 0
                    self._save_checkpoint(
                        best_ckpt_path,
                        "stage_b",
                        stage_ep,
                        global_epoch,
                        optimizer_b,
                        scheduler_b,
                        best_val_acc,
                        best_val_loss,
                        history,
                    )
                else:
                    no_improve_epochs += 1

                self._save_checkpoint(
                    last_ckpt_path,
                    "stage_b",
                    stage_ep,
                    global_epoch,
                    optimizer_b,
                    scheduler_b,
                    best_val_acc,
                    best_val_loss,
                    history,
                )
                print(
                    f"[Stage B {stage_ep}/{self.config.stage_b_epochs} | Ep {global_epoch}] "
                    f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                    f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | lr={lr_now:.6f} ({ep_dur:.1f}s)"
                )

                if no_improve_epochs >= self.config.early_stopping_patience:
                    print(
                        f"Early stopping triggered after {no_improve_epochs} epochs without validation improvement."
                    )
                    break

        total_duration = time.perf_counter() - overall_start
        _save_history_csv(history, self.training_artifacts_dir / "training_history.csv")
        _save_training_plots(history, self.training_artifacts_dir)

        report = {
            "model_architecture": MODEL_ARCHITECTURE,
            "num_classes": self.num_classes,
            "class_names": list(self.class_mapping["class_to_idx"].keys()),
            "train_image_count": len(self.train_dataset),
            "val_image_count": len(self.val_dataset),
            "batch_size": self.config.batch_size,
            "epochs_completed": len(history),
            "best_val_accuracy": round(best_val_acc, 4),
            "best_val_loss": round(best_val_loss, 4),
            "training_duration_sec": round(total_duration, 2),
            "device_used": str(self.device),
            "amp_enabled": self.use_amp,
            "imbalance_strategy": self.imbalance_strategy,
            "best_checkpoint_path": str(best_ckpt_path.resolve()),
            "last_checkpoint_path": str(last_ckpt_path.resolve()),
        }
        (self.training_artifacts_dir / "training_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        return report
