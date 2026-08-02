# Generated dataset schema

This directory is the default output location of
`python -m data_generation.generate_paired_dataset`.

The generator writes three MAT files:

```text
train_data.mat
val_data.mat
test_data.mat
```

DMBR and DDT read the same files and select different keys.

## Keys

| Key | Shape | Type | Description |
| --- | --- | --- | --- |
| `dmbr_input` | `(N, L)` | `float32` | Per-spectrum normalized DMBR input: measured raw noise + simulated clean Raman spectrum + simulated fluorescence background. |
| `background_removed_spectrum` | `(N, L)` | `float32` | Per-spectrum normalized DMBR target. The same array is used as the DDT spectral-domain input. |
| `ddt_input_dct` | `(N, L)` | `float32` | Orthogonal DCT of `background_removed_spectrum`. |
| `ddt_noise_dct_target` | `(N, L)` | `float32` | Orthogonal DCT of the normalized random-noise target. |
| `ddt_clean_target` | `(N, L)` | `float32` | Per-spectrum normalized simulated clean Raman spectrum used as the DDT clean target. |
| `rawdata` | `(N, L)` | `float32` | Cropped measured instrumental raw data before simulated signals are added. |
| `random_noise` | `(N, L)` | `float32` | Cropped random-noise component extracted from the measured data. |
| `clean_spectrum` | `(N, L)` | `float32` | Simulated clean Raman spectrum before normalization. |
| `wave_number` | `(1, L)` | numeric | Raman-shift axis shared by all samples. |
| `freq` | `(L, 1)` | numeric | Normalized DCT-frequency axis. |

`N` is the number of samples in the split and `L` is the spectral length.
