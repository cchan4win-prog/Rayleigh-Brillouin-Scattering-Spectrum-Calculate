# Rayleigh-Brillouin Scattering Spectrum Calculate

Calculate atmospheric Rayleigh-Brillouin (RB) spectra with a Pan/Smith Tenti S6 model port, fit two-channel Fabry-Perot interferometer (FPI) transmission scans, convolve the RB spectrum with the FPI transmission functions, and output the frequency response

```text
R = (I1 - I2) / (I1 + I2)
```

The main workflow is in `rb_fpi_pipeline.py`.

## Features

- Compute RB spectra from pressure and temperature.
- Read pressure and temperature automatically from ERA5 model-level NetCDF/HDF5 files.
- Fit FPI transmission scan files with columns:
  - column 1: scan step
  - column 2: channel 1 signal
  - column 3: channel 2 signal
  - column 4 and later: ignored
- Header or non-numeric lines in scan files are skipped automatically.
- Use FSR to convert scan step to frequency. Default FSR is `12.5 GHz`.
- Save plots, summaries, and response tables as text files.
- By default, outputs are saved beside the FPI scan file.

## Install

```bash
pip install -r requirements.txt
```

## Quick Start

Edit the `CONFIG` section at the top of `rb_fpi_pipeline.py`, then run:

```bash
python rb_fpi_pipeline.py
```

Or use command-line options.

### Manual Pressure/Temperature

```bash
python rb_fpi_pipeline.py ^
  --mode manual ^
  --pressure-hpa 850 ^
  --temperature-k 280 ^
  --fpi-scan-file C:\path\to\trans_scan.txt ^
  --fsr-ghz 12.5
```

Pressure can also be supplied directly in Pa:

```bash
python rb_fpi_pipeline.py --mode manual --pressure-pa 85000 --temperature-k 280
```

### ERA5 Profile

```bash
python rb_fpi_pipeline.py ^
  --mode era5 ^
  --era5-meteo-file C:\path\to\201510-11_130-.nc ^
  --era5-pressure-file C:\path\to\era5_real_heights-201510-11.nc ^
  --era5-heights-km 1.5 10 40 ^
  --fpi-scan-file C:\path\to\trans_scan.txt
```

The ERA5 reader expects:

- temperature variable: `t`, unit K
- height variable: `h_full`, unit m
- pressure variable: `p_full`, unit Pa

Temperature is linearly interpolated with height. Pressure is interpolated as `log(P)`.

## Outputs

For each atmosphere point, the pipeline writes:

- `rb_fpi_convolution_<label>.png`: four-panel plot
- `rb_fpi_summary_<label>.txt`: fitted parameters and diagnostics
- `rb_fpi_response_<label>.txt`: response table

The response table columns are:

```text
detune_GHz LOS_wind_m_s channel1_convolution channel2_convolution response_R
```

## RB Model

`pan_tenti_s6_rb_spectrum.py` is a Python port of the downloaded Pan/Smith `crbs6.m` Tenti S6 implementation. The air transport coefficients use:

```text
dynamic_viscosity = 1.458e-6 * T^(3/2) / (T + 110.4)
thermal_conductivity = 2.64638e-3 * T^(3/2) / (T + 245.4 * 10^(-12/T))
bulk_viscosity = 0.73 * dynamic_viscosity
```

Default optical settings:

```text
wavelength = 355 nm
scattering_angle = 180 deg
```

## Notes

- Pressure passed to the RB model is in Pa.
- If your data are in hPa, multiply by 100 or use `--pressure-hpa`.
- FPI scan frequency calibration is controlled by `--fsr-ghz`.
