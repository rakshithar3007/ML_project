"""CLI entry point for EfficientNet-B0 two-stage transfer learning."""

import argparse
from pathlib import Path

from ml.config import BACKEND_DIR, get_dataset_config
from ml.trainer import EfficientNetTrainer, TrainingConfig


def parse_args() -> argparse.Namespace:
    """Parse training command-line arguments."""
    parser = argparse.ArgumentParser(description="Train EfficientNet-B0 on E-Waste Vision dataset.")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size (default: 16).")
    parser.add_argument("--stage-a-epochs", type=int, default=5, help="Stage A head-only epochs (default: 5).")
    parser.add_argument("--stage-a-lr", type=float, default=1e-3, help="Stage A learning rate (default: 0.001).")
    parser.add_argument("--stage-b-epochs", type=int, default=20, help="Stage B fine-tuning epochs (default: 20).")
    parser.add_argument(
        "--stage-b-backbone-lr",
        type=float,
        default=1e-4,
        help="Stage B backbone learning rate (default: 0.0001).",
    )
    parser.add_argument(
        "--stage-b-head-lr",
        type=float,
        default=5e-4,
        help="Stage B classifier head learning rate (default: 0.0005).",
    )
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience in Stage B (default: 5).")
    parser.add_argument("--no-class-weights", action="store_true", help="Disable class-weighted CrossEntropyLoss.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Compute device.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count (default: 0).")
    parser.add_argument("--resume", action="store_true", help="Resume from last_checkpoint.pth.")
    return parser.parse_args()


def main() -> None:
    """Run EfficientNet-B0 training using Phase 2 splits."""
    args = parse_args()
    dataset_cfg = get_dataset_config()

    train_cfg = TrainingConfig(
        batch_size=args.batch_size,
        stage_a_epochs=args.stage_a_epochs,
        stage_a_lr=args.stage_a_lr,
        stage_b_epochs=args.stage_b_epochs,
        stage_b_backbone_lr=args.stage_b_backbone_lr,
        stage_b_head_lr=args.stage_b_head_lr,
        early_stopping_patience=args.patience,
        use_class_weights=not args.no_class_weights,
        random_seed=args.seed,
        image_size=dataset_cfg.image_size,
        num_workers=args.num_workers,
        device=args.device,
    )

    models_dir = BACKEND_DIR / "models" / "efficientnet_b0"
    training_artifacts_dir = dataset_cfg.output_dir / "training"

    trainer = EfficientNetTrainer(
        config=train_cfg,
        splits_dir=dataset_cfg.splits_dir,
        models_dir=models_dir,
        training_artifacts_dir=training_artifacts_dir,
        pretrained=True,
    )
    report = trainer.fit(resume=args.resume)

    print("\n=== Training Complete ===")
    print(f"Architecture:       {report['model_architecture']}")
    print(f"Epochs completed:   {report['epochs_completed']}")
    print(f"Best val accuracy:  {report['best_val_accuracy']:.4f}")
    print(f"Best val loss:      {report['best_val_loss']:.4f}")
    print(f"Duration:           {report['training_duration_sec']:.2f}s")
    print(f"Best checkpoint:    {report['best_checkpoint_path']}")


if __name__ == "__main__":
    main()
