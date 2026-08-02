
# UPS-RS: Code and Data

This repository contains the core reproducibility package for the two-stage
UPS-RS Raman preprocessing framework:

1. **DMBR** removes fiber-induced and fluorescence backgrounds while retaining
   Raman peaks and random instrumental noise.
2. **DDT** receives the DMBR output and its discrete cosine transform (DCT),
   then suppresses the remaining random noise.


## Repository layout

```text
dmbr/                         DMBR architecture and training entry point
ddt/                          DDT architecture and training entry point
pipeline/infer.py             Cascaded DMBR -> DDT inference
data_generation/              Noise preparation and paired-data generation
data/noise/                   Instrumental noise measurements
checkpoints/dmbr/             DMBR weights
data/generated/README.md       Shared MAT-file schema
checkpoints/ddt/              DDT weights
```

## Installation

The original development environment used Python 3.11.9. Install the pinned
packages with:

```bash
pip install -r requirements.txt
```

PyTorch should be installed with the CUDA build appropriate for the local GPU.

## Instrumental noise data

`data/noise/` contains raw MAT files and their corresponding
`*_processed.mat` derivatives. A processed file contains:

- `Rawdata`: measured fiber background plus detector noise;
- `Noise`: extracted random-noise component;
- `wave_number`: Raman-shift axis.

To regenerate processed noise files from the raw measurements:

```bash
python -m data_generation.prepare_noise
```



## Generate paired DMBR and DDT datasets

Run:

```bash
python -m data_generation.generate_paired_dataset
```

For each measured noise spectrum, one clean Raman spectrum `S` and one
fluorescence background `F` are simulated. The paired samples are constructed
as follows:

```text
DMBR input          = measured raw noise + S + F
DMBR target         = extracted random noise + S
DDT spectral input  = DMBR target
DDT DCT input       = DCT(DMBR target)
DDT clean target    = S
DDT DCT target      = DCT(extracted random noise)
```

Both models use the same random sample indices for the 8:1:1
training/validation/test split. The default random seed is 42. The generator
writes three shared files:

`data/generated/train_data.mat`, `val_data.mat`, and `test_data.mat`.
Both training entry points read these same files but select different MAT keys.
The generated MAT files are ignored by Git; their tracked schema description is
available in `data/generated/README.md`.

## Train DMBR

```bash
python -m dmbr.train
```



## Train DDT

```bash
python -m ddt.train
```



## Cascaded inference

After placing both trained checkpoints in their default directories, run:

```bash
python -m pipeline.infer --input-mat path/to/input.mat
```

By default, the input MAT file must contain a two-dimensional `Rawdata` array
with shape `(samples, spectral_points)` and a matching `wave_number` array.
Alternative MAT variable names can be selected with `--input-key` and
`--wave-number-key`.

The output MAT file contains the original spectra, normalized input,
intermediate DMBR output, final DDT predictions, and Raman-shift axis.
