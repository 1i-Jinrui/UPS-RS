
import argparse
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.fft import dct
from scipy.interpolate import UnivariateSpline


SPLIT_NAMES = ("train", "val", "test")


def pseudo_voigt(
    wave_number: np.ndarray, center: float, full_width: float
) -> np.ndarray:
    sigma = full_width / (2 * np.sqrt(2 * np.log(2)))
    gaussian = np.exp(-((wave_number - center) ** 2) / (2 * sigma**2)) / (
        sigma * np.sqrt(2 * np.pi)
    )
    lorentzian = (full_width / 2) / (
        np.pi * ((wave_number - center) ** 2 + (full_width / 2) ** 2)
    )
    profile = (1 - 0.6785) * gaussian + 0.6785 * lorentzian
    profile -= profile.min()
    maximum = profile.max()
    return profile / maximum if maximum else np.zeros_like(profile)


def min_max_normalize(
    data: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    minimum = np.min(data, axis=1, keepdims=True)
    maximum = np.max(data, axis=1, keepdims=True)
    scale = maximum - minimum
    scale[scale == 0] = 1e-10
    return (data - minimum) / scale, minimum, scale


def crop_center(
    raw_data: np.ndarray,
    noise: np.ndarray,
    wave_number: np.ndarray,
    target_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    current_length = raw_data.shape[1]
    if current_length < target_length:
        raise ValueError(
            f"Spectrum length {current_length} is below target length {target_length}."
        )
    if current_length == target_length:
        return raw_data, noise, wave_number
    start = (current_length - target_length) // 2
    end = start + target_length
    return raw_data[:, start:end], noise[:, start:end], wave_number[start:end]


def generate_fluorescence(
    length: int,
    rng: np.random.Generator,
    slope_range: tuple[float, float],
    point_range: tuple[int, int],
    spline_ratio_range: tuple[float, float],
) -> np.ndarray:
    x = np.linspace(-1, 1, length)
    slope = rng.uniform(*slope_range)
    linear = slope * (x - 1)
    point_count = int(rng.integers(point_range[0], point_range[1] + 1))
    control_x = np.linspace(-1, 1, point_count)
    ratio = rng.uniform(*spline_ratio_range)
    amplitude = ratio * np.mean(np.abs(linear))
    control_y = rng.uniform(-amplitude, amplitude, size=point_count)
    spline_order = min(3, point_count - 1)
    spline = UnivariateSpline(control_x, control_y, s=0, k=spline_order)(x)
    return linear + spline


def sample_peak_centers(
    rng: np.random.Generator,
    count: int,
    position_range: tuple[float, float],
    minimum_separation: float,
) -> list[float]:
    minimum, maximum = position_range
    free_span = maximum - minimum - minimum_separation * (count - 1)
    if free_span < 0:
        raise ValueError("Peak range is too narrow for the requested separation.")
    base = np.sort(rng.uniform(minimum, minimum + free_span, size=count))
    centers = base + np.arange(count) * minimum_separation
    rng.shuffle(centers)
    return centers.tolist()


def generate_clean_spectrum(
    wave_number: np.ndarray,
    fluorescence: np.ndarray,
    rng: np.random.Generator,
    peak_count_range: tuple[int, int],
    position_range: tuple[float, float],
    width_range: tuple[float, float],
    minimum_separation: float,
    intensity_ratio_range: tuple[float, float],
) -> np.ndarray:
    peak_count = int(rng.integers(peak_count_range[0], peak_count_range[1] + 1))
    centers = sample_peak_centers(
        rng, peak_count, position_range, minimum_separation
    )
    spectrum = np.zeros_like(wave_number, dtype=np.float64)
    for center in centers:
        width = float(rng.uniform(*width_range))
        nearest = int(np.argmin(np.abs(wave_number - center)))
        local_background = max(abs(float(fluorescence[nearest])), 1e-6)
        intensity = local_background * rng.uniform(*intensity_ratio_range)
        spectrum += pseudo_voigt(wave_number, center, width) * intensity
    return spectrum


def empty_buffers(fields: tuple[str, ...]) -> dict[str, list[np.ndarray]]:
    return {field: [] for field in fields}


def append_split(
    buffers: dict[str, dict[str, list[np.ndarray]]],
    arrays: dict[str, np.ndarray],
    split_indices: dict[str, np.ndarray],
) -> None:
    for split_name, indices in split_indices.items():
        for field, array in arrays.items():
            buffers[split_name][field].append(array[indices])


def split_indices(
    sample_count: int,
    rng: np.random.Generator,
    train_ratio: float,
    val_ratio: float,
) -> dict[str, np.ndarray]:
    permutation = rng.permutation(sample_count)
    train_end = int(train_ratio * sample_count)
    val_end = train_end + int(val_ratio * sample_count)
    return {
        "train": permutation[:train_end],
        "val": permutation[train_end:val_end],
        "test": permutation[val_end:],
    }


def save_splits(
    output_dir: Path,
    buffers: dict[str, dict[str, list[np.ndarray]]],
    wave_number: np.ndarray,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    frequency = np.linspace(0, 1, len(wave_number)).reshape(-1, 1)
    for split_name in SPLIT_NAMES:
        payload = {
            field: np.concatenate(chunks, axis=0)
            for field, chunks in buffers[split_name].items()
        }
        payload["wave_number"] = wave_number.reshape(1, -1)
        payload["freq"] = frequency
        destination = output_dir / f"{split_name}_data.mat"
        sio.savemat(destination, payload, do_compression=True)
        sample_count = len(next(iter(payload.values())))
        print(f"Saved {destination} ({sample_count} samples)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--noise-dir", type=Path, default=Path("data/noise")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/generated")
    )
    parser.add_argument("--target-length", type=int, default=1024)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-peaks", type=int, default=5)
    parser.add_argument("--max-peaks", type=int, default=10)
    parser.add_argument("--position-min", type=float, default=800.0)
    parser.add_argument("--position-max", type=float, default=2000.0)
    parser.add_argument("--width-min", type=float, default=12.0)
    parser.add_argument("--width-max", type=float, default=50.0)
    parser.add_argument("--minimum-separation", type=float, default=100.0)
    parser.add_argument("--intensity-ratio-min", type=float, default=0.03)
    parser.add_argument("--intensity-ratio-max", type=float, default=0.05)
    parser.add_argument("--slope-min", type=float, default=-30000.0)
    parser.add_argument("--slope-max", type=float, default=-200.0)
    parser.add_argument("--spline-points-min", type=int, default=4)
    parser.add_argument("--spline-points-max", type=int, default=8)
    parser.add_argument("--spline-ratio-min", type=float, default=0.05)
    parser.add_argument("--spline-ratio-max", type=float, default=0.10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.train_ratio + args.val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio must be below 1.")
    processed_files = sorted(args.noise_dir.glob("*_processed.mat"))
    if not processed_files:
        raise FileNotFoundError(
            f"No *_processed.mat files found in {args.noise_dir}"
        )

    shared_fields = (
        "dmbr_input",
        "background_removed_spectrum",
        "ddt_input_dct",
        "ddt_noise_dct_target",
        "ddt_clean_target",
        "rawdata",
        "random_noise",
        "clean_spectrum",
    )
    buffers = {
        split: empty_buffers(shared_fields) for split in SPLIT_NAMES
    }
    rng = np.random.default_rng(args.seed)
    reference_wave_number: np.ndarray | None = None

    for input_path in processed_files:
        source = sio.loadmat(input_path)
        raw_data = np.asarray(source["Rawdata"], dtype=np.float64)
        noise = np.asarray(source["Noise"], dtype=np.float64)
        wave_number = np.asarray(source["wave_number"]).reshape(-1)
        raw_data, noise, wave_number = crop_center(
            raw_data, noise, wave_number, args.target_length
        )
        if reference_wave_number is None:
            reference_wave_number = wave_number
        elif not np.allclose(reference_wave_number, wave_number):
            raise ValueError(f"Wavenumber axis mismatch in {input_path}")

        clean = np.empty_like(raw_data)
        fluorescence = np.empty_like(raw_data)
        for index in range(len(raw_data)):
            fluorescence[index] = generate_fluorescence(
                args.target_length,
                rng,
                (args.slope_min, args.slope_max),
                (args.spline_points_min, args.spline_points_max),
                (args.spline_ratio_min, args.spline_ratio_max),
            )
            clean[index] = generate_clean_spectrum(
                wave_number,
                fluorescence[index],
                rng,
                (args.min_peaks, args.max_peaks),
                (args.position_min, args.position_max),
                (args.width_min, args.width_max),
                args.minimum_separation,
                (args.intensity_ratio_min, args.intensity_ratio_max),
            )

        dmbr_input_unnormalized = raw_data + clean + fluorescence
        paired_noisy_unnormalized = noise + clean
        dmbr_input, _, _ = min_max_normalize(dmbr_input_unnormalized)
        paired_noisy, noisy_minimum, noisy_scale = min_max_normalize(
            paired_noisy_unnormalized
        )
        normalized_noise = (noise - noisy_minimum) / noisy_scale
        normalized_clean, _, _ = min_max_normalize(clean)

        shared_arrays = {
            "dmbr_input": dmbr_input.astype(np.float32),
            "background_removed_spectrum": paired_noisy.astype(np.float32),
            "ddt_input_dct": dct(
                paired_noisy, axis=1, norm="ortho"
            ).astype(np.float32),
            "ddt_noise_dct_target": dct(
                normalized_noise, axis=1, norm="ortho"
            ).astype(np.float32),
            "ddt_clean_target": normalized_clean.astype(np.float32),
            "rawdata": raw_data.astype(np.float32),
            "random_noise": noise.astype(np.float32),
            "clean_spectrum": clean.astype(np.float32),
        }
        indices = split_indices(
            len(raw_data), rng, args.train_ratio, args.val_ratio
        )
        append_split(buffers, shared_arrays, indices)
        print(f"Prepared paired samples from {input_path.name}")

    assert reference_wave_number is not None
    save_splits(args.output_dir, buffers, reference_wave_number)


if __name__ == "__main__":
    main()
