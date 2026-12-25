"""Held-out test set evaluation for trained EfficientNet-B0."""

import argparse
import csv
import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
from torch.utils.data import DataLoader

from ml.config import BACKEND_DIR, get_dataset_config
from ml.dataset import EWasteClassificationDataset
from ml.model import load_model_checkpoint, resolve_device
from ml.preprocessing import get_eval_transforms


def evaluate_model_on_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    class_names: list[str],
    device: torch.device,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a PyTorch classification model on a DataLoader and compute full metrics."""
    model.eval()
    all_preds: list[int] = []
    all_targets: list[int] = []
    all_confidences: list[float] = []
    total_inference_sec = 0.0

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            t0 = time.perf_counter()
            logits = model(images)
            if device.type == "cuda":
                torch.cuda.synchronize()
            total_inference_sec += time.perf_counter() - t0

            probs = torch.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(labels.tolist())
            all_confidences.extend(confs.cpu().tolist())

    num_samples = len(all_targets)
    avg_latency_ms = (total_inference_sec * 1000.0) / max(num_samples, 1)

    overall_acc = float(accuracy_score(all_targets, all_preds)) if num_samples else 0.0
    label_indices = list(range(len(class_names)))

    prec, rec, f1, support = precision_recall_fscore_support(
        all_targets,
        all_preds,
        labels=label_indices,
        average=None,
        zero_division=0,
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="weighted", zero_division=0
    )

    cm = confusion_matrix(all_targets, all_preds, labels=label_indices)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ckpt_size_mb = (
        round(checkpoint_path.stat().st_size / (1024 * 1024), 2)
        if checkpoint_path and checkpoint_path.is_file()
        else 0.0
    )

    per_class = []
    for idx, name in enumerate(class_names):
        per_class.append(
            {
                "class_index": idx,
                "class_name": name,
                "precision": round(float(prec[idx]), 4),
                "recall": round(float(rec[idx]), 4),
                "f1_score": round(float(f1[idx]), 4),
                "support": int(support[idx]),
            }
        )

    # Top confused off-diagonal pairs
    confused_pairs = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                confused_pairs.append(
                    {
                        "true_class": class_names[i],
                        "predicted_class": class_names[j],
                        "count": int(cm[i, j]),
                    }
                )
    confused_pairs.sort(key=lambda item: item["count"], reverse=True)

    return {
        "num_test_samples": num_samples,
        "num_classes": len(class_names),
        "overall_accuracy": round(overall_acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "avg_inference_latency_ms": round(avg_latency_ms, 3),
        "total_parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "checkpoint_size_mb": ckpt_size_mb,
        "per_class_metrics": per_class,
        "confusion_matrix": cm.tolist(),
        "top_confused_pairs": confused_pairs[:10],
        "predictions": [
            {
                "y_true": t,
                "y_pred": p,
                "confidence": round(float(c), 4),
                "correct": t == p,
            }
            for t, p, c in zip(all_targets, all_preds, all_confidences)
        ],
    }


def save_confusion_matrix_plot(
    cm: np.ndarray,
    class_names: list[str],
    output_path: Path,
    title: str = "EfficientNet-B0 Test Confusion Matrix",
) -> None:
    """Save a high-resolution confusion matrix with raw counts."""
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True Class",
        xlabel="Predicted Class",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)


def save_classwise_metrics_plot(
    per_class: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Save grouped bar chart of per-class precision, recall, and F1-score."""
    names = [row["class_name"] for row in per_class]
    precision = [row["precision"] for row in per_class]
    recall = [row["recall"] for row in per_class]
    f1 = [row["f1_score"] for row in per_class]

    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(x - width, precision, width, label="Precision", color="#2980b9")
    ax.bar(x, recall, width, label="Recall", color="#27ae60")
    ax.bar(x + width, f1, width, label="F1-Score", color="#8e44ad")

    ax.set_ylabel("Score")
    ax.set_title("Per-Class Precision, Recall, and F1-Score (Test Set)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def run_controlled_robustness_check(
    model: torch.nn.Module,
    test_manifest: Path,
    class_names: list[str],
    device: torch.device,
    image_size: int = 224,
    max_samples: int = 100,
) -> dict[str, Any]:
    """Evaluate accuracy on in-memory perturbed copies of test images without modifying originals."""
    with test_manifest.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))[:max_samples]

    transform = get_eval_transforms(image_size=image_size)
    perturbations = {
        "brightness_up_15pct": lambda img: ImageEnhance.Brightness(img).enhance(1.15),
        "contrast_down_15pct": lambda img: ImageEnhance.Contrast(img).enhance(0.85),
        "gaussian_blur_r1": lambda img: img.filter(ImageFilter.GaussianBlur(radius=1.0)),
    }

    results: dict[str, Any] = {"sample_count": len(rows), "perturbations": {}}
    model.eval()

    for name, fn in perturbations.items():
        correct = 0
        with torch.inference_mode():
            for row in rows:
                with Image.open(row["image_path"]) as img:
                    perturbed = fn(ImageOps.exif_transpose(img).convert("RGB"))
                tensor = transform(perturbed).unsqueeze(0).to(device)
                pred = int(model(tensor).argmax(dim=1).item())
                if pred == int(row["class_index"]):
                    correct += 1
        results["perturbations"][name] = {
            "accuracy": round(correct / max(len(rows), 1), 4),
        }
    return results


def run_evaluation(
    checkpoint_path: Path | None = None,
    test_manifest_path: Path | None = None,
    class_mapping_path: Path | None = None,
    output_dir: Path | None = None,
    batch_size: int = 16,
    device_str: str = "auto",
    include_robustness: bool = True,
) -> dict[str, Any]:
    """Run full held-out test set evaluation for EfficientNet-B0 and save all artifacts."""
    dataset_cfg = get_dataset_config()
    ckpt_path = checkpoint_path or (BACKEND_DIR / "models" / "efficientnet_b0" / "best_model.pth")
    test_manifest = test_manifest_path or (dataset_cfg.splits_dir / "test_manifest.csv")
    mapping_path = class_mapping_path or (
        test_manifest.parent / "class_mapping.json"
        if (test_manifest.parent / "class_mapping.json").is_file()
        else dataset_cfg.splits_dir / "class_mapping.json"
    )
    eval_dir = output_dir or (dataset_cfg.output_dir / "evaluation" / "efficientnet_b0")
    eval_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(device_str)
    model, ckpt = load_model_checkpoint(ckpt_path, device=device)

    class_mapping = ckpt["class_mapping"]
    class_names = [
        class_mapping["idx_to_class"][str(i)] for i in range(int(class_mapping["num_classes"]))
    ]
    image_size = int(ckpt.get("training_config", {}).get("image_size", dataset_cfg.image_size))

    test_ds = EWasteClassificationDataset(
        manifest_path=test_manifest,
        class_mapping_path=mapping_path,
        image_size=image_size,
    )
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    metrics = evaluate_model_on_loader(
        model=model,
        loader=test_loader,
        class_names=class_names,
        device=device,
        checkpoint_path=ckpt_path,
    )
    metrics["model_architecture"] = ckpt.get("model_architecture", "efficientnet_b0")
    metrics["device_used"] = str(device)
    metrics["checkpoint_path"] = str(ckpt_path.resolve())

    if include_robustness and len(test_ds) > 0:
        metrics["robustness_check"] = run_controlled_robustness_check(
            model=model,
            test_manifest=test_manifest,
            class_names=class_names,
            device=device,
            image_size=image_size,
        )

    # Save metrics.json (excluding verbose per-sample list from top-level summary if desired, or keep clean)
    metrics_to_save = {k: v for k, v in metrics.items() if k != "predictions"}
    (eval_dir / "metrics.json").write_text(json.dumps(metrics_to_save, indent=2), encoding="utf-8")

    # Save classification_report.csv
    with (eval_dir / "classification_report.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["class_index", "class_name", "precision", "recall", "f1_score", "support"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics["per_class_metrics"])

    # Save plots
    save_confusion_matrix_plot(
        np.array(metrics["confusion_matrix"]),
        class_names,
        eval_dir / "confusion_matrix.png",
    )
    save_classwise_metrics_plot(
        metrics["per_class_metrics"],
        eval_dir / "classwise_metrics.png",
    )

    # Save evaluation_summary.md
    weakest = sorted(metrics["per_class_metrics"], key=lambda r: r["f1_score"])[:3]
    strongest = sorted(metrics["per_class_metrics"], key=lambda r: r["f1_score"], reverse=True)[:3]
    lines = [
        "# EfficientNet-B0 Held-Out Test Evaluation Summary",
        "",
        f"- **Checkpoint:** `{ckpt_path}`",
        f"- **Device:** `{device}`",
        f"- **Test Samples:** {metrics['num_test_samples']} across {metrics['num_classes']} classes",
        f"- **Overall Accuracy:** {metrics['overall_accuracy']:.4f} ({metrics['overall_accuracy']*100:.2f}%)",
        f"- **Macro Precision / Recall / F1:** {metrics['macro_precision']:.4f} / {metrics['macro_recall']:.4f} / {metrics['macro_f1']:.4f}",
        f"- **Weighted Precision / Recall / F1:** {metrics['weighted_precision']:.4f} / {metrics['weighted_recall']:.4f} / {metrics['weighted_f1']:.4f}",
        f"- **Average Inference Latency:** {metrics['avg_inference_latency_ms']:.3f} ms/image",
        f"- **Parameters / Size:** {metrics['total_parameters']:,} / {metrics['checkpoint_size_mb']} MB",
        "",
        "## Strongest Classes (by F1-Score)",
        *[f"- `{r['class_name']}`: F1={r['f1_score']:.4f} (support={r['support']})" for r in strongest],
        "",
        "## Weakest Classes (by F1-Score)",
        *[f"- `{r['class_name']}`: F1={r['f1_score']:.4f} (support={r['support']})" for r in weakest],
        "",
        "## Most Frequently Confused Pairs",
        *[
            f"- `{p['true_class']}` -> `{p['predicted_class']}` ({p['count']} samples)"
            for p in metrics["top_confused_pairs"][:5]
        ],
    ]
    if "robustness_check" in metrics:
        lines.extend(["", "## Controlled Robustness Check (In-Memory Perturbations)"])
        for pname, pvals in metrics["robustness_check"]["perturbations"].items():
            lines.append(f"- `{pname}`: accuracy={pvals['accuracy']:.4f}")

    (eval_dir / "evaluation_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return metrics


def main() -> None:
    """CLI entry point for EfficientNet-B0 evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate trained EfficientNet-B0 on held-out test set.")
    parser.add_argument("--batch-size", type=int, default=16, help="Evaluation batch size.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Compute device.")
    parser.add_argument("--skip-robustness", action="store_true", help="Skip controlled perturbation check.")
    args = parser.parse_args()

    metrics = run_evaluation(
        batch_size=args.batch_size,
        device_str=args.device,
        include_robustness=not args.skip_robustness,
    )
    print("=== EfficientNet-B0 Test Evaluation ===")
    print(f"Test samples:    {metrics['num_test_samples']}")
    print(f"Accuracy:        {metrics['overall_accuracy']:.4f}")
    print(f"Macro F1:        {metrics['macro_f1']:.4f}")
    print(f"Weighted F1:     {metrics['weighted_f1']:.4f}")
    print(f"Latency:         {metrics['avg_inference_latency_ms']:.3f} ms/img")


if __name__ == "__main__":
    main()
