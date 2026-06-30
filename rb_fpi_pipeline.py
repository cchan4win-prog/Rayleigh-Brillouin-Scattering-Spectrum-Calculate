from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, curve_fit
from scipy.signal import find_peaks

from pan_tenti_s6_rb_spectrum import fwhm_hz, pan_tenti_s6_spectrum


# ============================== User Config ==============================
# Edit this section for ordinary use, or override values from the command line.

CONFIG = {
    # "manual" uses MANUAL_PRESSURE_* and MANUAL_TEMPERATURE_K.
    # "era5" reads a vertical profile and interpolates to ERA5_HEIGHTS_KM.
    "ATMOSPHERE_MODE": "era5",
    "MANUAL_PRESSURE_PA": None,
    "MANUAL_PRESSURE_HPA": 850.0,
    "MANUAL_TEMPERATURE_K": 280.0,
    "ERA5_METEO_FILE": r"C:\JOBS\era5\2015\201510-11_130-.nc",
    "ERA5_PRESSURE_FILE": r"C:\JOBS\era5\2015\era5_real_heights-201510-11.nc",
    "ERA5_HEIGHTS_KM": [1.5, 10.0, 40.0],
    "ERA5_TIME_INDEX": 0,
    "FPI_SCAN_FILE": r"C:\Users\ROG\Desktop\low_altitude_response\trans20151004130844.txt",
    "FSR_GHZ": 12.5,
    "SPEC_WIDTH_GHZ": 0.3,
    "DIVERGENCE_RAD": 2e-3,
    "WAVELENGTH_NM": 355.0,
    "SCATTERING_ANGLE_DEG": 180.0,
    "RB_FREQ_MIN_GHZ": -12.0,
    "RB_FREQ_MAX_GHZ": 12.0,
    "RB_FREQ_POINTS": 2401,
    "DETUNE_MIN_GHZ": -8.0,
    "DETUNE_MAX_GHZ": 8.0,
    "DETUNE_POINTS": 1601,
    # None means save beside the FPI scan file.
    "OUTPUT_DIR": None,
}


# ============================ Implementation =============================


@dataclass(frozen=True)
class FitResult:
    channel: str
    para1: float
    para3: float
    para4: float
    para5: float
    rmse: float
    r2: float


@dataclass(frozen=True)
class AtmospherePoint:
    label: str
    pressure_pa: float
    temperature_k: float
    height_m: float | None = None
    latitude: float | None = None
    longitude: float | None = None
    valid_time_s: float | None = None


def load_fpi_scan(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read scan file with columns: step, channel1, channel2, optional extras.

    Header or malformed rows are skipped automatically.
    """
    rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        cols = line.replace(",", " ").split()
        if len(cols) < 3:
            continue
        try:
            rows.append([float(cols[0]), float(cols[1]), float(cols[2])])
        except ValueError:
            continue
    if not rows:
        raise ValueError(f"No numeric scan rows found in {path}")
    data = np.asarray(rows, dtype=float)
    return data[:, 0], data[:, 1], data[:, 2]


def estimate_step_per_fsr(step: np.ndarray, channels: tuple[np.ndarray, ...]) -> float:
    spacings = []
    for y in channels:
        peaks, _ = find_peaks(y, prominence=0.08, distance=35)
        peak_steps = step[peaks]
        for i, p0 in enumerate(peak_steps):
            for p1 in peak_steps[i + 1 :]:
                spacing = abs(float(p1 - p0))
                if 1500 <= spacing <= 3000:
                    spacings.append(spacing)
    if not spacings:
        raise RuntimeError("Could not estimate scan steps per FSR from peak positions.")
    return float(np.median(spacings))


def transum_func(
    x_ghz: np.ndarray,
    para1: float,
    para3: float,
    para4: float,
    para5: float,
    fsr_ghz: float,
    spec_width_ghz: float,
    divergence_rad: float,
    n_terms: int = 30,
) -> np.ndarray:
    y = np.zeros_like(x_ghz, dtype=float)
    for n in range(n_terms):
        order = n + 1
        y += (
            para1**order
            * np.cos(2.0 * np.pi * order * (x_ghz - para4) * (1.0 + np.cos(divergence_rad)) / (2.0 * fsr_ghz))
            * np.exp(-((np.pi * order * spec_width_ghz * (1.0 + np.cos(divergence_rad)) / (2.0 * fsr_ghz)) ** 2))
            * np.sinc(2.0 * order * (x_ghz - para4) * (1.0 - np.cos(divergence_rad)) / (2.0 * fsr_ghz))
        )
    return para5 + para3 * (1.0 - para1) / (1.0 + para1) * (1.0 + 2.0 * y)


def fit_channel(
    freq_ghz: np.ndarray,
    signal: np.ndarray,
    channel: str,
    fsr_ghz: float,
    spec_width_ghz: float,
    divergence_rad: float,
) -> FitResult:
    p0 = [0.92, max(float(np.max(signal) - np.min(signal)), 1e-6), float(freq_ghz[np.argmax(signal)]), float(np.min(signal))]
    bounds = ([0.01, 0.0, float(freq_ghz.min() - fsr_ghz), -np.inf], [0.9999, np.inf, float(freq_ghz.max() + fsr_ghz), np.inf])

    def model(x: np.ndarray, para1: float, para3: float, para4: float, para5: float) -> np.ndarray:
        return transum_func(x, para1, para3, para4, para5, fsr_ghz, spec_width_ghz, divergence_rad)

    popt, _ = curve_fit(model, freq_ghz, signal, p0=p0, bounds=bounds, maxfev=20000)
    pred = model(freq_ghz, *popt)
    rmse = float(np.sqrt(np.mean((signal - pred) ** 2)))
    ss_res = float(np.sum((signal - pred) ** 2))
    ss_tot = float(np.sum((signal - np.mean(signal)) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    return FitResult(channel, float(popt[0]), float(popt[1]), float(popt[2]), float(popt[3]), rmse, float(r2))


def transmission(freq_ghz: np.ndarray, fit: FitResult, fsr_ghz: float, spec_width_ghz: float, divergence_rad: float) -> np.ndarray:
    return transum_func(freq_ghz, fit.para1, fit.para3, fit.para4, fit.para5, fsr_ghz, spec_width_ghz, divergence_rad)


def repeated_peak_positions(center_ghz: float, min_ghz: float, max_ghz: float, fsr_ghz: float) -> list[float]:
    return [float(center_ghz + n * fsr_ghz) for n in range(-20, 21) if min_ghz <= center_ghz + n * fsr_ghz <= max_ghz]


def choose_lock_crossing(
    fit1: FitResult,
    fit2: FitResult,
    scan_min_ghz: float,
    scan_max_ghz: float,
    fsr_ghz: float,
    spec_width_ghz: float,
    divergence_rad: float,
) -> tuple[float, tuple[float, float]]:
    margin = fsr_ghz
    peaks1 = repeated_peak_positions(fit1.para4, scan_min_ghz - margin, scan_max_ghz + margin, fsr_ghz)
    peaks2 = repeated_peak_positions(fit2.para4, scan_min_ghz - margin, scan_max_ghz + margin, fsr_ghz)
    pairs = []
    for p1 in peaks1:
        for p2 in peaks2:
            lo, hi = sorted((p1, p2))
            if lo < scan_max_ghz and hi > scan_min_ghz:
                pairs.append((hi - lo, lo, hi))
    if not pairs:
        raise RuntimeError("No neighboring channel peaks found.")
    _, left_peak, right_peak = min(pairs, key=lambda item: item[0])

    def diff(x: float) -> float:
        xx = np.array([x], dtype=float)
        return float(transmission(xx, fit1, fsr_ghz, spec_width_ghz, divergence_rad)[0] - transmission(xx, fit2, fsr_ghz, spec_width_ghz, divergence_rad)[0])

    grid = np.linspace(left_peak, right_peak, 1000)
    values = np.array([diff(float(x)) for x in grid])
    crossings = []
    for i in range(len(grid) - 1):
        if values[i] == 0 or values[i] * values[i + 1] < 0:
            crossings.append(brentq(diff, float(grid[i]), float(grid[i + 1])))
    if not crossings:
        raise RuntimeError("No transmission crossing found between neighboring peaks.")
    lock = min(crossings, key=lambda x: abs(x - 0.5 * (left_peak + right_peak)))
    return float(lock), (left_peak, right_peak)


def _read_scalar(dataset) -> float | None:
    try:
        return float(np.asarray(dataset[()]))
    except Exception:
        return None


def load_era5_profile(meteo_file: Path, pressure_file: Path, time_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float | None, float | None, float | None]:
    with h5py.File(meteo_file, "r") as meteo, h5py.File(pressure_file, "r") as pres:
        t = np.asarray(meteo["t"][time_index, ...], dtype=float)
        h = np.asarray(meteo["h_full"][time_index, ...], dtype=float) if "h_full" in meteo else np.asarray(pres["h_full"][time_index, ...], dtype=float)
        p = np.asarray(pres["p_full"][time_index, ...], dtype=float)

        while t.ndim > 1:
            t = t[:, 0]
        while h.ndim > 1:
            h = h[:, 0]
        while p.ndim > 1:
            p = p[:, 0]

        valid_time = _read_scalar(meteo["valid_time"][time_index]) if "valid_time" in meteo else None
        lat = _read_scalar(meteo["latitude"]) if "latitude" in meteo else None
        lon = _read_scalar(meteo["longitude"]) if "longitude" in meteo else None

    mask = np.isfinite(h) & np.isfinite(p) & np.isfinite(t) & (p > 0)
    h, p, t = h[mask], p[mask], t[mask]
    order = np.argsort(h)
    return h[order], p[order], t[order], lat, lon, valid_time


def atmosphere_from_era5(meteo_file: Path, pressure_file: Path, heights_km: list[float], time_index: int) -> list[AtmospherePoint]:
    height_m, pressure_pa, temperature_k, lat, lon, valid_time = load_era5_profile(meteo_file, pressure_file, time_index)
    points = []
    for height_km in heights_km:
        target_m = height_km * 1000.0
        if target_m < height_m.min() or target_m > height_m.max():
            raise ValueError(f"Height {height_km} km is outside ERA5 profile range {height_m.min()/1000:g}-{height_m.max()/1000:g} km")
        p_interp = float(np.exp(np.interp(target_m, height_m, np.log(pressure_pa))))
        t_interp = float(np.interp(target_m, height_m, temperature_k))
        points.append(AtmospherePoint(f"{height_km:g}km", p_interp, t_interp, target_m, lat, lon, valid_time))
    return points


def atmosphere_from_manual(pressure_pa: float | None, pressure_hpa: float, temperature_k: float) -> list[AtmospherePoint]:
    p_pa = float(pressure_pa if pressure_pa is not None else pressure_hpa * 100.0)
    return [AtmospherePoint(f"{temperature_k:g}K_{p_pa / 100.0:g}hPa", p_pa, float(temperature_k))]


def convolve_spectrum_with_transmission(
    detune_ghz: np.ndarray,
    rb_freq_ghz: np.ndarray,
    rb_spectrum_hz: np.ndarray,
    lock_ghz: float,
    fit: FitResult,
    fsr_ghz: float,
    spec_width_ghz: float,
    divergence_rad: float,
) -> np.ndarray:
    rb_freq_hz = rb_freq_ghz * 1e9
    result = np.empty_like(detune_ghz)
    for i, detune in enumerate(detune_ghz):
        filt = transmission(lock_ghz + detune + rb_freq_ghz, fit, fsr_ghz, spec_width_ghz, divergence_rad)
        result[i] = np.trapezoid(rb_spectrum_hz * filt, rb_freq_hz)
    return result


def monotonic_branch_around_zero(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = int(np.argmin(np.abs(x)))
    dy = np.diff(y)
    signs = np.sign(dy)
    left = center
    while left > 0:
        segment = signs[left - 1 : center]
        segment = segment[segment != 0]
        if segment.size and np.any(segment != segment[-1]):
            break
        left -= 1
    right = center
    while right < len(x) - 1:
        segment = signs[center : right + 1]
        segment = segment[segment != 0]
        if segment.size and np.any(segment != segment[0]):
            break
        right += 1
    branch_x = x[left : right + 1]
    branch_y = y[left : right + 1]
    while len(branch_y) > 2:
        d = np.diff(branch_y)
        nz = d[np.abs(d) > 1e-14]
        if nz.size == 0 or np.all(nz >= 0) or np.all(nz <= 0):
            break
        if abs(branch_x[0]) > abs(branch_x[-1]):
            branch_x = branch_x[1:]
            branch_y = branch_y[1:]
        else:
            branch_x = branch_x[:-1]
            branch_y = branch_y[:-1]
    return branch_x, branch_y


def safe_label(label: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in label.replace(".", "p"))


def run_point(
    point: AtmospherePoint,
    output_dir: Path,
    freq_scan_ghz: np.ndarray,
    ch1: np.ndarray,
    ch2: np.ndarray,
    fit1: FitResult,
    fit2: FitResult,
    lock_ghz: float,
    peak_pair: tuple[float, float],
    step_per_fsr: float,
    args: argparse.Namespace,
) -> tuple[Path, Path, Path]:
    wavelength_m = args.wavelength_nm * 1e-9
    rb_freq_hz = np.linspace(args.rb_freq_min_ghz * 1e9, args.rb_freq_max_ghz * 1e9, args.rb_freq_points)
    rb = pan_tenti_s6_spectrum(
        rb_freq_hz,
        pressure_pa=point.pressure_pa,
        temperature_k=point.temperature_k,
        wavelength_m=wavelength_m,
        scattering_angle_deg=args.scattering_angle_deg,
    )
    rb_freq_ghz = rb.frequency_hz / 1e9

    detune_ghz = np.linspace(args.detune_min_ghz, args.detune_max_ghz, args.detune_points)
    t1 = transmission(lock_ghz + detune_ghz, fit1, args.fsr_ghz, args.spec_width_ghz, args.divergence_rad)
    t2 = transmission(lock_ghz + detune_ghz, fit2, args.fsr_ghz, args.spec_width_ghz, args.divergence_rad)
    scan_detune_ghz = freq_scan_ghz - lock_ghz
    conv1 = convolve_spectrum_with_transmission(detune_ghz, rb_freq_ghz, rb.spectrum_hz, lock_ghz, fit1, args.fsr_ghz, args.spec_width_ghz, args.divergence_rad)
    conv2 = convolve_spectrum_with_transmission(detune_ghz, rb_freq_ghz, rb.spectrum_hz, lock_ghz, fit2, args.fsr_ghz, args.spec_width_ghz, args.divergence_rad)
    response = (conv1 - conv2) / (conv1 + conv2)
    los_wind_ms = detune_ghz * 1e9 * wavelength_m / 2.0
    branch_detune, branch_response = monotonic_branch_around_zero(detune_ghz, response)
    branch_wind = branch_detune * 1e9 * wavelength_m / 2.0

    rb_plot = np.interp(detune_ghz, rb_freq_ghz, rb.spectrum_hz, left=0.0, right=0.0)
    rb_plot_norm = rb_plot / np.nanmax(rb_plot)

    output_dir.mkdir(parents=True, exist_ok=True)
    label = safe_label(point.label)
    plot_path = output_dir / f"rb_fpi_convolution_{label}.png"
    summary_path = output_dir / f"rb_fpi_summary_{label}.txt"
    response_path = output_dir / f"rb_fpi_response_{label}.txt"

    fig, axes = plt.subplots(4, 1, figsize=(11, 12), sharex=False, constrained_layout=True)
    axes[0].plot(detune_ghz, t1, label="channel1 transmission", color="tab:blue")
    axes[0].plot(detune_ghz, t2, label="channel2 transmission", color="tab:orange")
    axes[0].scatter(scan_detune_ghz, ch1, s=14, color="tab:blue", alpha=0.55, label="channel1 scan")
    axes[0].scatter(scan_detune_ghz, ch2, s=14, color="tab:orange", alpha=0.55, label="channel2 scan")
    axes[0].axvline(0.0, color="black", lw=1.0, alpha=0.5)
    axes[0].set_ylabel("Transmission")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].plot(detune_ghz, rb_plot_norm, color="tab:green", label="RB spectrum (Pan/Smith Tenti S6)")
    axes[1].set_ylabel("RB spectrum\npeak-normalized")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    axes[2].plot(detune_ghz, conv1, color="tab:blue", label="channel1 convolution")
    axes[2].plot(detune_ghz, conv2, color="tab:orange", label="channel2 convolution")
    axes[2].axvline(0.0, color="black", lw=1.0, alpha=0.5)
    axes[2].set_ylabel("Weighted\ntransmission")
    axes[2].grid(True, alpha=0.25)
    axes[2].legend()

    axes[3].plot(branch_detune, branch_response, color="tab:red", label="R = (I1-I2)/(I1+I2)")
    axes[3].axvline(0.0, color="black", lw=1.0, alpha=0.5)
    axes[3].axhline(0.0, color="black", lw=0.8, alpha=0.3)
    axes[3].set_xlabel("Laser frequency detuning from lock point (GHz)")
    axes[3].set_ylabel("Frequency\nresponse R")
    axes[3].grid(True, alpha=0.25)
    axes[3].legend(loc="best")
    wind_axis = axes[3].secondary_xaxis("top", functions=(lambda ghz: ghz * 1e9 * wavelength_m / 2.0, lambda ms: ms * 2.0 / wavelength_m / 1e9))
    wind_axis.set_xlabel("Equivalent LOS wind speed (m/s)")

    height_text = f", height={point.height_m / 1000:g} km" if point.height_m is not None else ""
    fig.suptitle(f"RB-FPI response ({point.temperature_k:.2f} K, {point.pressure_pa / 100:.4g} hPa{height_text})")
    fig.savefig(plot_path, dpi=220)
    plt.close(fig)

    np.savetxt(
        response_path,
        np.column_stack([detune_ghz, los_wind_ms, conv1, conv2, response]),
        fmt="%.12e",
        header="detune_GHz LOS_wind_m_s channel1_convolution channel2_convolution response_R",
        comments="",
    )

    lines = [
        "rb_model = Pan/Smith crbs6.m Python port",
        f"label = {point.label}",
        f"height_m = {point.height_m}",
        f"pressure_pa = {point.pressure_pa}",
        f"pressure_hpa = {point.pressure_pa / 100.0}",
        f"temperature_k = {point.temperature_k}",
        f"latitude = {point.latitude}",
        f"longitude = {point.longitude}",
        f"valid_time_seconds_since_1970 = {point.valid_time_s}",
        f"wavelength_nm = {args.wavelength_nm}",
        f"scattering_angle_deg = {args.scattering_angle_deg}",
        f"fsr_GHz = {args.fsr_ghz}",
        f"step_per_fsr = {step_per_fsr}",
        f"lock_frequency_GHz_on_fit_axis = {lock_ghz}",
        f"neighbor_peak_pair_GHz = {peak_pair[0]}, {peak_pair[1]}",
        f"dynamic_viscosity_pa_s = {rb.dynamic_viscosity}",
        f"bulk_viscosity_pa_s = {rb.bulk_viscosity}",
        f"thermal_conductivity_w_m_k = {rb.thermal_conductivity}",
        f"Pan_Tenti_y = {rb.y}",
        f"RB_FWHM_GHz = {fwhm_hz(rb.frequency_hz, rb.spectrum_hz) / 1e9}",
        f"channel1_fit = Para1 {fit1.para1}, Para3 {fit1.para3}, Para4 {fit1.para4}, Para5 {fit1.para5}, R2 {fit1.r2}",
        f"channel2_fit = Para1 {fit2.para1}, Para3 {fit2.para3}, Para4 {fit2.para4}, Para5 {fit2.para5}, R2 {fit2.r2}",
        f"convolution_at_lock_channel1 = {np.interp(0.0, detune_ghz, conv1)}",
        f"convolution_at_lock_channel2 = {np.interp(0.0, detune_ghz, conv2)}",
        f"R_at_lock = {np.interp(0.0, detune_ghz, response)}",
        f"monotonic_detune_range_GHz = {branch_detune[0]}, {branch_detune[-1]}",
        f"monotonic_LOS_wind_range_m_s = {branch_wind[0]}, {branch_wind[-1]}",
        f"plot = {plot_path}",
        f"response_txt = {response_path}",
    ]
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return plot_path, summary_path, response_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Calculate RB spectrum, FPI convolution, and frequency response.")
    parser.add_argument("--mode", choices=["manual", "era5"], default=CONFIG["ATMOSPHERE_MODE"])
    parser.add_argument("--pressure-pa", type=float, default=CONFIG["MANUAL_PRESSURE_PA"])
    parser.add_argument("--pressure-hpa", type=float, default=CONFIG["MANUAL_PRESSURE_HPA"])
    parser.add_argument("--temperature-k", type=float, default=CONFIG["MANUAL_TEMPERATURE_K"])
    parser.add_argument("--era5-meteo-file", type=Path, default=Path(CONFIG["ERA5_METEO_FILE"]))
    parser.add_argument("--era5-pressure-file", type=Path, default=Path(CONFIG["ERA5_PRESSURE_FILE"]))
    parser.add_argument("--era5-heights-km", type=float, nargs="+", default=CONFIG["ERA5_HEIGHTS_KM"])
    parser.add_argument("--era5-time-index", type=int, default=CONFIG["ERA5_TIME_INDEX"])
    parser.add_argument("--fpi-scan-file", type=Path, default=Path(CONFIG["FPI_SCAN_FILE"]))
    parser.add_argument("--fsr-ghz", type=float, default=CONFIG["FSR_GHZ"])
    parser.add_argument("--spec-width-ghz", type=float, default=CONFIG["SPEC_WIDTH_GHZ"])
    parser.add_argument("--divergence-rad", type=float, default=CONFIG["DIVERGENCE_RAD"])
    parser.add_argument("--wavelength-nm", type=float, default=CONFIG["WAVELENGTH_NM"])
    parser.add_argument("--scattering-angle-deg", type=float, default=CONFIG["SCATTERING_ANGLE_DEG"])
    parser.add_argument("--rb-freq-min-ghz", type=float, default=CONFIG["RB_FREQ_MIN_GHZ"])
    parser.add_argument("--rb-freq-max-ghz", type=float, default=CONFIG["RB_FREQ_MAX_GHZ"])
    parser.add_argument("--rb-freq-points", type=int, default=CONFIG["RB_FREQ_POINTS"])
    parser.add_argument("--detune-min-ghz", type=float, default=CONFIG["DETUNE_MIN_GHZ"])
    parser.add_argument("--detune-max-ghz", type=float, default=CONFIG["DETUNE_MAX_GHZ"])
    parser.add_argument("--detune-points", type=int, default=CONFIG["DETUNE_POINTS"])
    parser.add_argument("--output-dir", type=Path, default=Path(CONFIG["OUTPUT_DIR"]) if CONFIG["OUTPUT_DIR"] else None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = args.output_dir or args.fpi_scan_file.resolve().parent

    step, ch1, ch2 = load_fpi_scan(args.fpi_scan_file)
    step_per_fsr = estimate_step_per_fsr(step, (ch1, ch2))
    freq_scan_ghz = step * args.fsr_ghz / step_per_fsr
    fit1 = fit_channel(freq_scan_ghz, ch1, "channel1", args.fsr_ghz, args.spec_width_ghz, args.divergence_rad)
    fit2 = fit_channel(freq_scan_ghz, ch2, "channel2", args.fsr_ghz, args.spec_width_ghz, args.divergence_rad)
    lock_ghz, peak_pair = choose_lock_crossing(fit1, fit2, float(freq_scan_ghz.min()), float(freq_scan_ghz.max()), args.fsr_ghz, args.spec_width_ghz, args.divergence_rad)

    if args.mode == "manual":
        points = atmosphere_from_manual(args.pressure_pa, args.pressure_hpa, args.temperature_k)
    else:
        points = atmosphere_from_era5(args.era5_meteo_file, args.era5_pressure_file, args.era5_heights_km, args.era5_time_index)

    for point in points:
        plot_path, summary_path, response_path = run_point(
            point,
            output_dir,
            freq_scan_ghz,
            ch1,
            ch2,
            fit1,
            fit2,
            lock_ghz,
            peak_pair,
            step_per_fsr,
            args,
        )
        print(f"{point.label}: plot={plot_path}")
        print(f"{point.label}: summary={summary_path}")
        print(f"{point.label}: response={response_path}")


if __name__ == "__main__":
    main()
