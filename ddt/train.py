
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from ddt.model import DualTransformerAlignedNet


class SpectraDataset(Dataset):
    def __init__(self, mat_path: Path, patch_size: int) -> None:
        data = sio.loadmat(mat_path)
        self.noisy_dct = data["ddt_input_dct"]
        self.noise_dct = data["ddt_noise_dct_target"]
        self.clean = data["ddt_clean_target"]
        self.noisy = data["background_removed_spectrum"]
        remainder = self.clean.shape[1] % patch_size
        self.pad_length = 0 if remainder == 0 else patch_size - remainder

    def __len__(self) -> int:
        return len(self.clean)

    def _tensor(self, array: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(array).float()
        if self.pad_length:
            tensor = F.pad(tensor, (0, self.pad_length))
        return tensor.unsqueeze(0)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self._tensor(self.noisy[index]),
            self._tensor(self.noisy_dct[index]),
            self._tensor(self.clean[index]),
            self._tensor(self.noise_dct[index]),
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calculate_losses(
    outputs: dict[str, torch.Tensor],
    target_clean: torch.Tensor,
    target_noise_dct: torch.Tensor,
    spatial_weight: float,
    dct_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    final = F.mse_loss(outputs["final_clean"], target_clean)
    spatial = F.mse_loss(outputs["aux_spatial"], target_clean)
    dct_loss = F.mse_loss(outputs["aux_dct"], target_noise_dct)
    with torch.no_grad():
        monitor = F.mse_loss(outputs["monitor_dct_spatial"], target_clean)
    total = final + spatial_weight * spatial + dct_weight * dct_loss
    return total, {
        "total": total,
        "final": final,
        "spatial": spatial,
        "dct": dct_loss,
        "monitor": monitor,
    }


def run_epoch(
    model: DualTransformerAlignedNet,
    loader: DataLoader,
    device: torch.device,
    spatial_weight: float,
    dct_weight: float,
    optimizer: torch.optim.Optimizer | None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {name: 0.0 for name in ("total", "final", "spatial", "dct", "monitor")}

    for noisy, noisy_dct, clean, noise_dct in loader:
        noisy = noisy.to(device)
        noisy_dct = noisy_dct.to(device)
        clean = clean.to(device)
        noise_dct = noise_dct.to(device)
        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            outputs = model(noisy, noisy_dct)
            loss, components = calculate_losses(
                outputs, clean, noise_dct, spatial_weight, dct_weight
            )
            if training:
                loss.backward()
                optimizer.step()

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
        "--checkpoint-dir", type=Path, default=Path("checkpoints/ddt")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/ddt")
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--num-blocks", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument(
        "--mode", choices=("spatial_main", "dct_main"), default="spatial_main"
    )
    parser.add_argument("--spatial-weight", type=float, default=0.25)
    parser.add_argument("--dct-weight", type=float, default=0.5)
    parser.add_argument("--t0", type=int, default=20)
    parser.add_argument("--t-mult", type=int, default=2)
    parser.add_argument("--eta-min", type=float, default=1e-6)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--checkpoint-frequency", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stopping", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        SpectraDataset(args.train_mat, args.patch_size),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        SpectraDataset(args.val_mat, args.patch_size),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    model = DualTransformerAlignedNet(
        dim=args.dim,
        num_blocks=args.num_blocks,
        num_heads=args.num_heads,
        mode=args.mode,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=args.t0, T_mult=args.t_mult, eta_min=args.eta_min
    )
    writer = SummaryWriter(args.output_dir / "tensorboard")

    best_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, float | int]] = []

    def save_checkpoint(path: Path, epoch: int) -> None:
        torch.save(
            {
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "best_val_loss": best_loss,
                "config_mode": args.mode,
                "dim": args.dim,
                "num_blocks": args.num_blocks,
                "num_heads": args.num_heads,
            },
            path,
        )

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            device,
            args.spatial_weight,
            args.dct_weight,
            optimizer,
        )
        with torch.no_grad():
            val_metrics = run_epoch(
                model,
                val_loader,
                device,
                args.spatial_weight,
                args.dct_weight,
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
            save_checkpoint(args.checkpoint_dir / "best_model.pth", epoch)
        else:
            stale_epochs += 1

        if epoch % args.checkpoint_frequency == 0:
            save_checkpoint(
                args.checkpoint_dir / f"model_epoch_{epoch}.pth", epoch
            )

        if args.early_stopping and stale_epochs >= args.patience:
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
