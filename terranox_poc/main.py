"""
Terranox AI – Uranium Discovery PoC
Entry point for SSL pre-training on multi-spectral satellite tiles.

Usage:
    python main.py --tile_dir data/tiles --epochs 100 --batch_size 32
"""

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SimCLR pre-training on multi-spectral geospatial tiles"
    )
    p.add_argument("--tile_dir", type=str, required=True, help="Directory containing .tif tile files")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--in_channels", type=int, default=4, help="Number of spectral bands")
    p.add_argument("--backbone", type=str, default="resnet50", choices=["resnet18", "resnet34", "resnet50"])
    p.add_argument("--proj_dim", type=int, default=128)
    p.add_argument("--val_split", type=float, default=0.1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    p.add_argument("--save_every", type=int, default=10)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # -- lazy imports so the CLI remains fast even without GPU deps installed
    from src.data.dataset import build_dataloaders
    from src.data.preprocessing import build_ssl_transform
    from src.models.simclr import SimCLR
    from src.training.trainer import SimCLRTrainer
    from src.utils.visualization import plot_training_curves

    tile_dir = Path(args.tile_dir)
    if not tile_dir.exists():
        print(f"[error] tile_dir does not exist: {tile_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"[config] tile_dir={tile_dir}  backbone={args.backbone}  "
          f"in_channels={args.in_channels}  epochs={args.epochs}")

    transform = build_ssl_transform()
    train_loader, val_loader = build_dataloaders(
        tile_dir=tile_dir,
        transform=transform,
        batch_size=args.batch_size,
        val_split=args.val_split,
        num_workers=args.num_workers,
    )
    print(f"[data] {len(train_loader.dataset)} train tiles, {len(val_loader.dataset)} val tiles")

    model = SimCLR(
        in_channels=args.in_channels,
        backbone=args.backbone,
        proj_dim=args.proj_dim,
    )

    trainer = SimCLRTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=args.lr,
        weight_decay=args.weight_decay,
        temperature=args.temperature,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
    )

    start_epoch = 0
    if args.resume:
        start_epoch = trainer.load_checkpoint(args.resume)
        print(f"[resume] Loaded checkpoint from epoch {start_epoch}")

    history = trainer.train(epochs=args.epochs, save_every=args.save_every)

    # save training curve plot
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    plot_training_curves(history, save_path=output_dir / "training_curves.png")
    print(f"[done] Training complete. Curves saved to {output_dir / 'training_curves.png'}")


if __name__ == "__main__":
    main()
