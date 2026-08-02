
import argparse
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
import torch_dct as dct

from ddt.model import DualTransformerAlignedNet
from dmbr.model import DeepMultiBranchResNet


def normalize_rows(data: np.ndarray) -> np.ndarray:
    minimum = np.min(data, axis=1, keepdims=True)
    maximum = np.max(data, axis=1, keepdims=True)
    scale = maximum - minimum
    scale[scale == 0] = 1e-10
    return (data - minimum) / scale


def state_dict_from_checkpoint(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if isinstance(checkpoint, dict):
        return checkpoint
    raise TypeError("Unsupported checkpoint format.")


def load_models(
    dmbr_checkpoint_path: Path,
    ddt_checkpoint_path: Path,
    device: torch.device,
) -> tuple[DeepMultiBranchResNet, DualTransformerAlignedNet]:
    dmbr_checkpoint = torch.load(
        dmbr_checkpoint_path, map_location=device, weights_only=True
    )
    dmbr = DeepMultiBranchResNet(use_dropout=True)
    dmbr.load_state_dict(state_dict_from_checkpoint(dmbr_checkpoint))
    dmbr.to(device).eval()

    ddt_checkpoint = torch.load(
        ddt_checkpoint_path, map_location=device, weights_only=True
    )
    metadata = ddt_checkpoint if isinstance(ddt_checkpoint, dict) else {}
    ddt_model = DualTransformerAlignedNet(
        dim=int(metadata.get("dim", 128)),
        num_blocks=int(metadata.get("num_blocks", 6)),
        num_heads=int(metadata.get("num_heads", 4)),
        mode=str(metadata.get("config_mode", "spatial_main")),
    )
    ddt_model.load_state_dict(state_dict_from_checkpoint(ddt_checkpoint))
    ddt_model.to(device).eval()
    return dmbr, ddt_model


def infer_batches(
    spectra: np.ndarray,
    dmbr: DeepMultiBranchResNet,
    ddt_model: DualTransformerAlignedNet,
    device: torch.device,
    batch_size: int,
    patch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    dmbr_outputs: list[np.ndarray] = []
    final_outputs: list[np.ndarray] = []

    for start in range(0, len(spectra), batch_size):
        batch = torch.from_numpy(
            spectra[start : start + batch_size]
        ).float()

        batch = batch.unsqueeze(1).to(device)


        background_removed = dmbr(batch)


        minimum = background_removed.amin(dim=-1, keepdim=True)
        maximum = background_removed.amax(dim=-1, keepdim=True)
        background_removed = (background_removed - minimum) / (
            maximum - minimum
        ).clamp_min(1e-10)


        background_removed_dct = dct.dct(
            background_removed,
            norm="ortho",
        )

        original_length = background_removed.shape[-1]
        remainder = original_length % patch_size
        pad_length = (
            0 if remainder == 0 else patch_size - remainder
        )

        if pad_length:
            ddt_spatial = F.pad(
                background_removed,
                (0, pad_length),
            )
            ddt_frequency = F.pad(
                background_removed_dct,
                (0, pad_length),
            )
        else:
            ddt_spatial = background_removed
            ddt_frequency = background_removed_dct


        denoised = ddt_model(
            ddt_spatial,
            ddt_frequency,
        )["final_clean"]

        if pad_length:
            denoised = denoised[..., :original_length]

        dmbr_outputs.append(
            background_removed.squeeze(1).cpu().numpy()
        )
        final_outputs.append(
            denoised.squeeze(1).cpu().numpy()
        )

    return (
        np.concatenate(dmbr_outputs, axis=0),
        np.concatenate(final_outputs, axis=0),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-mat", type=Path, required=True)
    parser.add_argument(
        "--output-mat", type=Path, default=Path("outputs/inference_result.mat")
    )
    parser.add_argument("--input-key", default="Rawdata")
    parser.add_argument("--wave-number-key", default="wave_number")
    parser.add_argument(
        "--dmbr-checkpoint",
        type=Path,
        default=Path("checkpoints/dmbr/best_model.pth"),
    )
    parser.add_argument(
        "--ddt-checkpoint",
        type=Path,
        default=Path("checkpoints/ddt/best_model.pth"),
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patch-size", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = sio.loadmat(args.input_mat)
    if args.input_key not in source:
        raise KeyError(f"Missing MAT variable: {args.input_key}")
    if args.wave_number_key not in source:
        raise KeyError(f"Missing MAT variable: {args.wave_number_key}")

    raw_spectra = np.asarray(source[args.input_key], dtype=np.float32)
    if raw_spectra.ndim == 1:
        raw_spectra = raw_spectra.reshape(1, -1)
    if raw_spectra.ndim != 2:
        raise ValueError("Input spectra must have shape (samples, spectral_points).")
    normalized_input = normalize_rows(raw_spectra).astype(np.float32)
    wave_number = np.asarray(source[args.wave_number_key]).reshape(-1)
    if normalized_input.shape[1] != len(wave_number):
        raise ValueError("Spectrum length and wavenumber length do not match.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dmbr, ddt_model = load_models(
        args.dmbr_checkpoint, args.ddt_checkpoint, device
    )
    with torch.no_grad():
        background_removed, predictions = infer_batches(
            normalized_input,
            dmbr,
            ddt_model,
            device,
            args.batch_size,
            args.patch_size,
        )

    args.output_mat.parent.mkdir(parents=True, exist_ok=True)
    sio.savemat(
        args.output_mat,
        {
            "Rawdata": raw_spectra,
            "input_normalized": normalized_input,
            "dmbr_output": background_removed,
            "predictions": predictions,
            "wave_number": wave_number.reshape(1, -1),
        },
        do_compression=True,
    )
    print(f"Saved inference result to {args.output_mat}")


if __name__ == "__main__":
    main()
