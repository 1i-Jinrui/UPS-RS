
import argparse
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.optimize import minimize
from scipy.signal import savgol_filter


def select_wavenumber_range(
    raw_data: np.ndarray,
    wave_number: np.ndarray,
    minimum: float,
    maximum: float,
) -> tuple[np.ndarray, np.ndarray]:
    indices = np.where((wave_number >= minimum) & (wave_number <= maximum))[0]
    if not len(indices):
        raise ValueError("The requested wavenumber range contains no samples.")
    return raw_data[:, indices], wave_number[indices]


def fit_background(
    spectrum: np.ndarray,
    fiber_background: np.ndarray,
    wave_number: np.ndarray,
    degree: int,
    max_iterations: int,
    tolerance: float,
) -> np.ndarray:
    fitted = spectrum.copy()
    fluorescence = np.poly1d(
        np.polyfit(
            wave_number,
            savgol_filter(spectrum - fiber_background, 15, 3),
            degree,
        )
    )(wave_number)
    coefficient = 0.5

    for _ in range(max_iterations):
        result = minimize(
            lambda value: abs(
                np.mean(fitted - float(value[0]) * fiber_background - fluorescence)
            ),
            x0=np.array([coefficient]),
            method="SLSQP",
        )
        coefficient = float(result.x[0])
        candidate = coefficient * fiber_background + fluorescence
        if abs(np.mean(candidate)) < abs(np.mean(fitted)):
            fitted = candidate

        fluorescence = np.abs(fitted - coefficient * fiber_background)
        fluorescence = np.poly1d(
            np.polyfit(
                wave_number,
                savgol_filter(fluorescence, 15, 3),
                degree,
            )
        )(wave_number)
        residual = np.mean(
            np.abs(fitted - coefficient * fiber_background - fluorescence)
        )
        if residual <= tolerance:
            break

    return spectrum - coefficient * fiber_background - fluorescence


def process_file(
    input_path: Path,
    output_path: Path,
    wavenumber_min: float,
    wavenumber_max: float,
    degree: int,
    max_iterations: int,
    tolerance: float,
    sg_window: int,
    sg_order: int,
) -> None:
    source = sio.loadmat(input_path)
    raw_data = np.asarray(source["Rawdata"], dtype=np.float64)
    wave_number = np.asarray(source["wave_number"]).reshape(-1)
    raw_data, wave_number = select_wavenumber_range(
        raw_data, wave_number, wavenumber_min, wavenumber_max
    )
    if raw_data.shape[1] <= sg_window:
        raise ValueError(
            f"{input_path.name}: spectrum length must exceed SG window {sg_window}."
        )

    fiber_background = np.mean(raw_data, axis=0)
    corrected = np.empty_like(raw_data)
    for index, spectrum in enumerate(raw_data):
        residual = fit_background(
            spectrum,
            fiber_background,
            wave_number,
            degree,
            max_iterations,
            tolerance,
        )
        corrected[index] = residual - savgol_filter(
            residual, sg_window, sg_order
        )
        print(f"{input_path.name}: {index + 1}/{len(raw_data)}", end="\r")
    print()

    trim = sg_window // 2
    raw_data = raw_data[:, trim:-trim]
    corrected = corrected[:, trim:-trim]
    wave_number = wave_number[trim:-trim]
    corrected -= np.mean(corrected, axis=0, keepdims=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sio.savemat(
        output_path,
        {
            "Rawdata": raw_data.astype(np.float32),
            "Noise": corrected.astype(np.float32),
            "wave_number": wave_number.reshape(-1, 1),
        },
        do_compression=True,
    )
    print(f"Saved {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=Path("data/noise")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/noise")
    )
    parser.add_argument("--wavenumber-min", type=float, default=0.0)
    parser.add_argument("--wavenumber-max", type=float, default=22000.0)
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--max-iterations", type=int, default=200)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--sg-window", type=int, default=201)
    parser.add_argument("--sg-order", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_files = sorted(
        path
        for path in args.input_dir.glob("*.mat")
        if not path.stem.endswith("_processed")
    )
    if not raw_files:
        raise FileNotFoundError(f"No raw .mat files found in {args.input_dir}")
    for input_path in raw_files:
        output_path = args.output_dir / f"{input_path.stem}_processed.mat"
        process_file(
            input_path,
            output_path,
            args.wavenumber_min,
            args.wavenumber_max,
            args.degree,
            args.max_iterations,
            args.tolerance,
            args.sg_window,
            args.sg_order,
        )


if __name__ == "__main__":
    main()
