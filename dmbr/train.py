
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from dmbr.model import DeepMultiBranchResNet


class SpectraDataset(Dataset):
    def __init__(self, mat_path: Path) -> None:
        data = sio.loadmat(mat_path)
        self.inputs = data["dmbr_input"]
        self.targets = data["background_removed_spectrum"]

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.inputs[index]).float().unsqueeze(0),
            torch.from_numpy(self.targets[index]).float().unsqueeze(0),
        )


def dmbr_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    msd_weight: float,
    constraint_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    squared_difference = (prediction - target) ** 2
    ssd = torch.mean(torch.sum(squared_difference, dim=-1))
    msd = torch.mean(torch.max(squared_difference, dim=-1).values)
    constraint = torch.mean(
        torch.sum(torch.relu(target - prediction), dim=-1)
    )
    total = ssd + msd_weight * msd + constraint_weight * constraint
    return total, {
        "ssd": ssd,
        "msd": msd_weight * msd,
        "constraint": constraint_weight * constraint,
    }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: DeepMultiBranchResNet,
    loader: DataLoader,
    device: torch.device,
    msd_weight: float,
    constraint_weight: float,
    optimizer: torch.optim.Optimizer | None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {"total": 0.0, "ssd": 0.0, "msd": 0.0, "constraint": 0.0}

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            predictions = model(inputs)
            loss, components = dmbr_loss(
                predictions, targets, msd_weight, constraint_weight
            )
            if training:
                loss.backward()
                optimizer.step()

        totals["total"] += loss.item()
        for name, value in components.items():
            totals[name] += value.item()

    return {name: value / len(loader) for name, value in totals.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-mat",
        type=Path,
        default=Path("data/generated/train_data.mat"),
    )
    parser.add_argument(
        "--val-mat",
        type=Path,
        default=Path("data/generated/val_data.mat"),
    )
    parser.add_argument(
        "--checkpoint-dir", type=Path, default=Path("checkpoints/dmbr")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/dmbr")
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--msd-weight", type=float, default=50.0)
    parser.add_argument("--constraint-weight", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=2000)
    parser.add_argument("--checkpoint-frequency", type=int, default=500)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--disable-early-stopping", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        SpectraDataset(args.train_mat),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        SpectraDataset(args.val_mat),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    model = DeepMultiBranchResNet(use_dropout=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=5e-5
    )
    writer = SummaryWriter(args.output_dir / "tensorboard")

    best_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            device,
            args.msd_weight,
            args.constraint_weight,
            optimizer,
        )
        with torch.no_grad():
            val_metrics = run_epoch(
                model,
                val_loader,
                device,
                args.msd_weight,
                args.constraint_weight,
                optimizer=None,
            )
        scheduler.step()

        row: dict[str, float | int] = {"epoch": epoch}
        row.update({f"train_{k}": v for k, v in train_metrics.items()})
        row.update({f"val_{k}": v for k, v in val_metrics.items()})
        row["learning_rate"] = scheduler.get_last_lr()[0]
        history.append(row)
        for name, value in train_metrics.items():
            writer.add_scalar(f"train/{name}", value, epoch)
        for name, value in val_metrics.items():
            writer.add_scalar(f"validation/{name}", value, epoch)

        print(
            f"Epoch [{epoch}/{args.epochs}] "
            f"train={train_metrics['total']:.6f} "
            f"val={val_metrics['total']:.6f} "
            f"lr={scheduler.get_last_lr()[0]:.6g}"
        )

        if val_metrics["total"] < best_loss:
            best_loss = val_metrics["total"]
            best_epoch = epoch
            stale_epochs = 0
            torch.save(model.state_dict(), args.checkpoint_dir / "best_model.pth")
        else:
            stale_epochs += 1

        if epoch % args.checkpoint_frequency == 0:
            torch.save(
                model.state_dict(),
                args.checkpoint_dir / f"model_epoch_{epoch}.pth",
            )

        if not args.disable_early_stopping and stale_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    writer.close()
    log_path = args.output_dir / "training_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as handle:
        writer_csv = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer_csv.writeheader()
        writer_csv.writerows(history)
    print(f"Best validation loss: {best_loss:.6f} at epoch {best_epoch}.")
    print(f"Training log: {log_path}")


if __name__ == "__main__":
    main()
