"""Fair multi-architecture model comparison (EfficientNet-B0 vs MobileNetV3-Large vs ResNet50)."""

import argparse
from contextlib import nullcontext
import csv
import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    ResNet50_Weights,
    mobilenet_v3_large,
    resnet50,
)

from ml.config import BACKEND_DIR, get_dataset_config
from ml.dataset import EWasteClassificationDataset
from ml.evaluate import evaluate_model_on_loader
from ml.model import load_model_checkpoint, resolve_device
from ml.trainer import compute_class_weights, set_reproducible_seed

SUPPORTED_COMPARISON_MODELS = ("mobilenet_v3_large", "resnet50")


def build_comparison_model(
    architecture: str,
    num_classes: int,
    pretrained: bool = True,
    device: torch.device | str | None = None,
) -> nn.Module:
    """Initialize MobileNetV3-Large or ResNet50 with a replaced classification head."""
    arch = architecture.strip().lower()
    if arch == "mobilenet_v3_large":
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        model = mobilenet_v3_large(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif arch == "resnet50":
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported comparison architecture: {architecture}")

    if device is not None:
        model = model.to(device)
    return model


def _freeze_for_head_training(model: nn.Module, architecture: str) -> None:
    """Freeze backbone layers for Stage A head training."""
    for param in model.parameters():
        param.requires_grad = False
    head = model.fc if architecture == "resnet50" else model.classifier
    for param in head.parameters():
        param.requires_grad = True


def _train_comparison_model(
    architecture: str,
    model_dir: Path,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    class_mapping: dict[str, Any],
    device: torch.device,
    stage_a_epochs: int,
    stage_b_epochs: int,
    lr_head: float = 1e-3,
    lr_backbone: float = 1e-4,
) -> tuple[Path, float]:
    """Train an alternative model using validation selection and save best_model.pth."""
    model_dir.mkdir(parents=True, exist_ok=True)
    num_classes = int(class_mapping["num_classes"])
    model = build_comparison_model(architecture, num_classes=num_classes, pretrained=True, device=device)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    best_val_acc = -1.0
    best_ckpt_path = model_dir / "best_model.pth"
    t_start = time.perf_counter()

    def run_epoch(loader: DataLoader, optimizer: torch.optim.Optimizer | None) -> tuple[float, float]:
        is_train = optimizer is not None
        model.train(is_train)
        total_loss = 0.0
        total_correct = 0
        total_n = 0
        grad_ctx = nullcontext() if is_train else torch.inference_mode()
        amp_ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()

        with grad_ctx:
            for imgs, labels in loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                if is_train and optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                with amp_ctx:
                    out = model(imgs)
                    loss = criterion(out, labels)
                if is_train and optimizer is not None:
                    if scaler is not None:
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        optimizer.step()
                bs = labels.size(0)
                total_loss += float(loss.item()) * bs
                total_correct += int((out.argmax(dim=1) == labels).sum().item())
                total_n += bs
        return total_loss / max(total_n, 1), total_correct / max(total_n, 1)

    # Stage A
    if stage_a_epochs > 0:
        _freeze_for_head_training(model, architecture)
        head_params = model.fc.parameters() if architecture == "resnet50" else model.classifier.parameters()
        opt_a = AdamW(head_params, lr=lr_head, weight_decay=1e-4)
        for ep in range(1, stage_a_epochs + 1):
            tr_loss, tr_acc = run_epoch(train_loader, opt_a)
            va_loss, va_acc = run_epoch(val_loader, None)
            print(f"[{architecture} Stage A {ep}/{stage_a_epochs}] train_acc={tr_acc:.4f} val_acc={va_acc:.4f}")
            if va_acc > best_val_acc:
                best_val_acc = va_acc
                torch.save(
                    {
                        "model_architecture": architecture,
                        "model_state_dict": model.state_dict(),
                        "class_mapping": class_mapping,
                        "best_val_acc": best_val_acc,
                    },
                    best_ckpt_path,
                )

    # Stage B
    if stage_b_epochs > 0:
        for param in model.parameters():
            param.requires_grad = True
        opt_b = AdamW(model.parameters(), lr=lr_backbone, weight_decay=1e-4)
        for ep in range(1, stage_b_epochs + 1):
            tr_loss, tr_acc = run_epoch(train_loader, opt_b)
            va_loss, va_acc = run_epoch(val_loader, None)
            print(f"[{architecture} Stage B {ep}/{stage_b_epochs}] train_acc={tr_acc:.4f} val_acc={va_acc:.4f}")
            if va_acc > best_val_acc:
                best_val_acc = va_acc
                torch.save(
                    {
                        "model_architecture": architecture,
                        "model_state_dict": model.state_dict(),
                        "class_mapping": class_mapping,
                        "best_val_acc": best_val_acc,
                    },
                    best_ckpt_path,
                )

    duration = time.perf_counter() - t_start
    (model_dir / "class_mapping.json").write_text(json.dumps(class_mapping, indent=2), encoding="utf-8")
    return best_ckpt_path, round(duration, 2)


def _save_comparison_chart(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Save 2x2 comparison chart for accuracy, macro F1, model size, and latency."""
    names = [r["model_name"] for r in rows]
    accs = [r["test_accuracy"] * 100.0 for r in rows]
    f1s = [r["macro_f1"] * 100.0 for r in rows]
    sizes = [r["model_size_mb"] for r in rows]
    latencies = [r["avg_inference_latency_ms"] for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    colors = ["#2980b9", "#27ae60", "#8e44ad"][: len(names)]

    axes[0, 0].bar(names, accs, color=colors)
    axes[0, 0].set_title("Test Accuracy (%)")
    axes[0, 0].set_ylim(0, 105)

    axes[0, 1].bar(names, f1s, color=colors)
    axes[0, 1].set_title("Macro F1-Score (%)")
    axes[0, 1].set_ylim(0, 105)

    axes[1, 0].bar(names, sizes, color=colors)
    axes[1, 0].set_title("Model Checkpoint Size (MB)")

    axes[1, 1].bar(names, latencies, color=colors)
    axes[1, 1].set_title("Avg Inference Latency (ms/image)")

    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def run_comparison(
    batch_size: int = 16,
    stage_a_epochs: int = 1,
    stage_b_epochs: int = 0,
    device_str: str = "auto",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Train MobileNetV3-Large & ResNet50 and compare against EfficientNet-B0 on the test set."""
    set_reproducible_seed(seed)
    device = resolve_device(device_str)
    dataset_cfg = get_dataset_config()
    splits_dir = dataset_cfg.splits_dir
    eval_root = dataset_cfg.output_dir / "evaluation"
    eval_root.mkdir(parents=True, exist_ok=True)

    mapping_path = splits_dir / "class_mapping.json"
    class_mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    num_classes = int(class_mapping["num_classes"])
    class_names = [class_mapping["idx_to_class"][str(i)] for i in range(num_classes)]

    train_ds = EWasteClassificationDataset(splits_dir / "train_manifest.csv", mapping_path, image_size=224)
    val_ds = EWasteClassificationDataset(splits_dir / "val_manifest.csv", mapping_path, image_size=224)
    test_ds = EWasteClassificationDataset(splits_dir / "test_manifest.csv", mapping_path, image_size=224)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    weights, _ = compute_class_weights(splits_dir / "train_manifest.csv", num_classes)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))

    comparison_rows: list[dict[str, Any]] = []

    # 1. Primary EfficientNet-B0 (read-only; never overwritten)
    eff_ckpt_path = BACKEND_DIR / "models" / "efficientnet_b0" / "best_model.pth"
    eff_model, _ = load_model_checkpoint(eff_ckpt_path, device=device)
    eff_metrics = evaluate_model_on_loader(eff_model, test_loader, class_names, device, eff_ckpt_path)

    eff_train_report_path = dataset_cfg.output_dir / "training" / "training_report.json"
    eff_train_dur = 0.0
    if eff_train_report_path.is_file():
        eff_hist_path = dataset_cfg.output_dir / "training" / "training_history.csv"
        if eff_hist_path.is_file():
            with eff_hist_path.open("r", encoding="utf-8") as h:
                eff_train_dur = sum(float(r["epoch_duration_sec"]) for r in csv.DictReader(h))

    comparison_rows.append(
        {
            "model_name": "efficientnet_b0",
            "test_accuracy": eff_metrics["overall_accuracy"],
            "macro_precision": eff_metrics["macro_precision"],
            "macro_recall": eff_metrics["macro_recall"],
            "macro_f1": eff_metrics["macro_f1"],
            "weighted_f1": eff_metrics["weighted_f1"],
            "num_parameters": eff_metrics["total_parameters"],
            "model_size_mb": eff_metrics["checkpoint_size_mb"],
            "avg_inference_latency_ms": eff_metrics["avg_inference_latency_ms"],
            "training_duration_sec": round(eff_train_dur, 2),
        }
    )

    # 2. Alternative models
    model_dirs = {
        "mobilenet_v3_large": BACKEND_DIR / "models" / "mobilenet_v3",
        "resnet50": BACKEND_DIR / "models" / "resnet50",
    }
    for arch, m_dir in model_dirs.items():
        ckpt_path, train_dur = _train_comparison_model(
            architecture=arch,
            model_dir=m_dir,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            class_mapping=class_mapping,
            device=device,
            stage_a_epochs=stage_a_epochs,
            stage_b_epochs=stage_b_epochs,
        )
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        alt_model = build_comparison_model(arch, num_classes=num_classes, pretrained=False, device=device)
        alt_model.load_state_dict(ckpt["model_state_dict"])
        alt_metrics = evaluate_model_on_loader(alt_model, test_loader, class_names, device, ckpt_path)

        comparison_rows.append(
            {
                "model_name": arch,
                "test_accuracy": alt_metrics["overall_accuracy"],
                "macro_precision": alt_metrics["macro_precision"],
                "macro_recall": alt_metrics["macro_recall"],
                "macro_f1": alt_metrics["macro_f1"],
                "weighted_f1": alt_metrics["weighted_f1"],
                "num_parameters": alt_metrics["total_parameters"],
                "model_size_mb": alt_metrics["checkpoint_size_mb"],
                "avg_inference_latency_ms": alt_metrics["avg_inference_latency_ms"],
                "training_duration_sec": train_dur,
            }
        )

    csv_path = eval_root / "model_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comparison_rows)

    _save_comparison_chart(comparison_rows, eval_root / "model_comparison.png")
    return comparison_rows


def main() -> None:
    """CLI entry point for model comparison."""
    parser = argparse.ArgumentParser(description="Compare EfficientNet-B0 with MobileNetV3-Large and ResNet50.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--stage-a-epochs", type=int, default=1)
    parser.add_argument("--stage-b-epochs", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = run_comparison(
        batch_size=args.batch_size,
        stage_a_epochs=args.stage_a_epochs,
        stage_b_epochs=args.stage_b_epochs,
        device_str=args.device,
        seed=args.seed,
    )
    for row in rows:
        print(
            f"{row['model_name']}: acc={row['test_accuracy']:.4f}, "
            f"macro_f1={row['macro_f1']:.4f}, size={row['model_size_mb']}MB, "
            f"latency={row['avg_inference_latency_ms']}ms"
        )


if __name__ == "__main__":
    main()
