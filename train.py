"""Train the HybridChess value network from saved positions."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from neural_network import ChessValueNetwork


def load_data(data_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    files = sorted(data_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No training data in {data_dir}. Generate teacher or self-play data first.")
    xs, ys = [], []
    for path in files:
        with np.load(path) as archive:
            if "positions" not in archive or "values" not in archive:
                print(f"Skipping unrecognized archive: {path}")
                continue
            x, y = archive["positions"], archive["values"]
            if x.ndim != 4 or x.shape[1:] != (18, 8, 8) or y.shape != (len(x),):
                print(f"Skipping invalid archive: {path}")
                continue
            xs.append(x.astype(np.float32, copy=False))
            ys.append(y.astype(np.float32, copy=False))
    if not xs:
        raise ValueError("No valid version-1 training archives found.")
    x = torch.from_numpy(np.concatenate(xs, axis=0))
    y = torch.from_numpy(np.concatenate(ys, axis=0))
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Training data contains NaN or infinite values.")
    if y.min() < -1 or y.max() > 1:
        raise ValueError("Value targets must be in [-1, 1].")
    return x, y


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HybridChess value network.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"),
                        help="Directory for checkpoints (default: models)")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("epochs and batch-size must be positive; lr must be positive")

    device = torch.device("cpu")
    torch.set_num_threads(4)
    x, y = load_data(args.data_dir)
    print(f"Loaded {len(x):,} positions on {device}")

    models_dir = args.models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    latest_path = models_dir / "latest.pt"
    if latest_path.exists() and not args.resume:
        raise FileExistsError(
            f"{latest_path} already exists. Choose a new --models-dir or use --resume "
            "only if you intentionally want to continue that exact experiment."
        )

    model = ChessValueNetwork(args.channels, args.blocks).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    start_epoch = 0
    if args.resume:
        if not latest_path.exists():
            raise FileNotFoundError(f"Cannot resume: {latest_path} does not exist.")
        checkpoint = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint.get("epoch", 0))
        print(f"Resumed from epoch {start_epoch}")

    loader = DataLoader(TensorDataset(x, y), batch_size=args.batch_size,
                        shuffle=True, num_workers=0)
    loss_fn = nn.MSELoss()
    model.train()
    for epoch in range(start_epoch + 1, start_epoch + args.epochs + 1):
        total_loss = 0.0
        seen = 0
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch_x.to(device))
            loss = loss_fn(prediction, batch_y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(batch_x)
            seen += len(batch_x)
        mean_loss = total_loss / max(seen, 1)
        checkpoint = {
            "format_version": 1, "epoch": epoch,
            "channels": args.channels, "residual_blocks": args.blocks,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": mean_loss, "training_positions": len(x),
        }
        torch.save(checkpoint, latest_path)
        torch.save(checkpoint, models_dir / f"cycle_{epoch:04d}.pt")
        print(f"Epoch {epoch}: MSE={mean_loss:.6f}; checkpoint saved to {models_dir}.")
    print("Training finished. Search does not use this checkpoint yet.")


if __name__ == "__main__":
    main()
