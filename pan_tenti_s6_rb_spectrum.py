from __future__ import annotations

# Python port of the Pan/Smith Tenti S6 Matlab implementation (`crbs6.m` and
# `w0_func.m`). See THIRD_PARTY_NOTICES.md for the original BSD-style notice.

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import wofz


K_B = 1.3806503e-23
AMU = 1.66053886e-27
M_AIR_KG = AMU * 28.9634

OUT_DIR = Path(__file__).resolve().parent / "rb_spectrum_outputs"


@dataclass(frozen=True)
class PanS6Result:
    frequency_hz: np.ndarray
    spectrum_hz: np.ndarray
    raw_spontaneous: np.ndarray
    raw_coherent: np.ndarray
    xi: np.ndarray
    y: float
    q: float
    v0: float
    dynamic_viscosity: float
    bulk_viscosity: float
    thermal_conductivity: float
    rlx_int: float
    eukenf: float


def dynamic_viscosity_air(temperature_k: float | np.ndarray) -> float | np.ndarray:
    """Atmospheric dynamic viscosity from the user-specified empirical formula."""
    temperature_k = np.asarray(temperature_k, dtype=float)
    value = 1.458e-6 * temperature_k**1.5 / (temperature_k + 110.4)
    return float(value) if value.ndim == 0 else value


def thermal_conductivity_air(temperature_k: float | np.ndarray) -> float | np.ndarray:
    """Atmospheric thermal conductivity from the user-specified empirical formula."""
    temperature_k = np.asarray(temperature_k, dtype=float)
    value = 2.64638e-3 * temperature_k**1.5 / (temperature_k + 245.4 * 10.0 ** (-12.0 / temperature_k))
    return float(value) if value.ndim == 0 else value


def scattering_wavenumber(wavelength_m: float, scattering_angle_deg: float) -> float:
    return 4.0 * np.pi * np.sin(np.deg2rad(scattering_angle_deg) / 2.0) / wavelength_m


def _pan_w0(z: complex) -> complex:
    # Matlab w0_func.m returns -i*pi*faddeeva(z) for the convention used by
    # Pan/Smith crbs6.m.
    return -1j * np.pi * wofz(z)


def _crbs6(y: float, rlx_int: float, eukenf: float, c_int: float, c_tr: float, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gamma_int = c_int / (c_tr + c_int)
    j020 = -y
    j100 = -gamma_int * y / rlx_int
    j001 = j100 * c_tr / c_int
    j100001 = j100 * np.sqrt(c_tr / c_int)
    j110 = j100 * 5.0 / 6.0 + j020 * 2.0 / 3.0
    j011110 = j100 * np.sqrt(5.0 / (8.0 * c_int))
    j_nu = 0.4 * (1.5 + c_int) + (3.0 + c_int) / (2.0 * rlx_int) + 9.0 * eukenf / (16.0 * rlx_int**2)
    j_de = -1.0 + (4.0 / 15.0) * eukenf * (1.5 + c_int) + (c_int / 3.0) * eukenf / rlx_int
    j_co = -y * (2.0 * gamma_int / 3.0)
    j011 = j_co * j_nu / j_de

    cohsig = np.empty_like(xi, dtype=float)
    sptsig = np.empty_like(xi, dtype=float)

    for i, xi_i in enumerate(xi):
        z = complex(float(xi_i), float(y))
        w0 = _pan_w0(z)
        w1 = -np.sqrt(np.pi) + z * w0
        w2 = z * w1
        w3 = -0.5 * np.sqrt(np.pi) + z * w2
        w4 = z * w3
        w5 = -3.0 * np.sqrt(np.pi) / 4.0 + z * w4
        w6 = z * w5

        i0000 = w0 / np.sqrt(np.pi)
        i0100 = (z * w0 - np.sqrt(np.pi)) * np.sqrt(2.0 / np.pi)
        i0001 = i0100
        i0010 = (2.0 * w2 - w0) / np.sqrt(6.0 * np.pi)
        i1000 = i0010
        i0011 = (2.0 * w3 - 3.0 * w1) / np.sqrt(5.0 * np.pi)
        i1100 = i0011
        i0101 = 2.0 * w2 / np.sqrt(np.pi)
        i0110 = (-w1 + 2.0 * w3) / np.sqrt(3.0 * np.pi)
        i1001 = i0110
        i0111 = (-3.0 * w2 + 2.0 * w4) * np.sqrt(2.0 / (5.0 * np.pi))
        i1101 = i0111
        i1111 = (13.0 * w2 - 12.0 * w4 + 4.0 * w6) / (5.0 * np.sqrt(np.pi))
        i1010 = (5.0 * w0 - 4.0 * w2 + 4.0 * w4) / (6.0 * np.sqrt(np.pi))
        i1110 = (7.0 * w1 - 8.0 * w3 + 4.0 * w5) / np.sqrt(30.0 * np.pi)
        i1011 = i1110

        a = np.zeros((6, 6), dtype=complex)
        a[:, 0] = -j020 * np.array([i0000, i0001, i0011, i0010, 0, 0]) + np.array([1j, 0, 0, 0, 0, 0])
        a[:, 1] = -j020 * np.array([i0100, i0101, i0111, i0110, 0, 0]) + np.array([0, 1j, 0, 0, 0, 0])
        a[:, 2] = (
            (j020 - j110) * np.array([i1100, i1101, i1111, i1110, 0, 0])
            + j011110 * np.array([0, 0, 0, 0, -i0100, -i0101])
            + np.array([0, 0, -1j, 0, 0, 0])
        )
        a[:, 3] = (
            (j020 - j100) * np.array([i1000, i1001, i1011, i1010, 0, 0])
            + j100001 * np.array([0, 0, 0, 0, -i0000, -i0001])
            + np.array([0, 0, 0, -1j, 0, 0])
        )
        a[:, 4] = (
            j100001 * np.array([i1000, i1001, i1011, i1010, 0, 0])
            + (j001 - j020) * np.array([0, 0, 0, 0, i0000, i0001])
            + np.array([0, 0, 0, 0, 1j, 0])
        )
        a[:, 5] = (
            j011110 * np.array([i1100, i1101, i1111, i1110, 0, 0])
            + (j011 - j020) * np.array([0, 0, 0, 0, i0100, i0101])
            + np.array([0, 0, 0, 0, 0, 1j])
        )

        b = np.zeros((6, 2), dtype=complex)
        b[:, 0] = -np.array([i0100, i0101, i0111, i0110, 0, 0])
        b[:, 1] = -np.array([i0000, i0001, i0011, i0010, 0, 0])

        c = np.linalg.solve(a, b)
        cohsig[i] = float(np.real(c[0, 0] * np.conj(c[0, 0])))
        sptsig[i] = float(2.0 * np.real(c[0, 1]))

    return cohsig, sptsig


def pan_tenti_s6_spectrum(
    frequency_hz: np.ndarray,
    pressure_pa: float,
    temperature_k: float,
    wavelength_m: float = 355e-9,
    scattering_angle_deg: float = 180.0,
    molecular_mass_kg: float = M_AIR_KG,
    c_int: float = 1.0,
) -> PanS6Result:
    """Compute spontaneous RB spectrum using the downloaded Pan/Smith S6 Matlab model."""
    frequency_hz = np.asarray(frequency_hz, dtype=float)
    q = scattering_wavenumber(wavelength_m, scattering_angle_deg)
    viscosity = dynamic_viscosity_air(temperature_k)
    bulk_vis = viscosity * 0.73
    thermal_cond = thermal_conductivity_air(temperature_k)
    v0 = np.sqrt(2.0 * K_B * temperature_k / molecular_mass_kg)
    xi = frequency_hz / (q * v0 / (2.0 * np.pi))

    c_tr = 1.5
    n0 = pressure_pa / (temperature_k * K_B)
    y = n0 * K_B * temperature_k / (q * v0 * viscosity)
    gamma_int = c_int / (c_tr + c_int)
    rlx_int = 1.5 * bulk_vis / (viscosity * gamma_int)
    eukenf = molecular_mass_kg * thermal_cond / (viscosity * K_B * (c_tr + c_int))

    raw_coh, raw_spt = _crbs6(float(y), float(rlx_int), float(eukenf), c_int, c_tr, xi)
    area = np.trapezoid(raw_spt, frequency_hz)
    if not np.isfinite(area) or abs(area) < 1e-300:
        raise FloatingPointError("Pan S6 spontaneous spectrum area is invalid.")
    spectrum_hz = raw_spt / area

    return PanS6Result(
        frequency_hz=frequency_hz,
        spectrum_hz=spectrum_hz,
        raw_spontaneous=raw_spt,
        raw_coherent=raw_coh,
        xi=xi,
        y=float(y),
        q=float(q),
        v0=float(v0),
        dynamic_viscosity=float(viscosity),
        bulk_viscosity=float(bulk_vis),
        thermal_conductivity=float(thermal_cond),
        rlx_int=float(rlx_int),
        eukenf=float(eukenf),
    )


def fwhm_hz(frequency_hz: np.ndarray, spectrum: np.ndarray) -> float:
    half = 0.5 * float(np.nanmax(spectrum))
    above = np.flatnonzero(spectrum >= half)
    if above.size < 2:
        return float("nan")
    return float(frequency_hz[above[-1]] - frequency_hz[above[0]])


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute RB spectrum with the downloaded Pan/Smith Tenti S6 Matlab model port.")
    parser.add_argument("--pressure-pa", type=float, default=None)
    parser.add_argument("--pressure-hpa", type=float, default=850.0)
    parser.add_argument("--temperature-k", type=float, default=280.0)
    parser.add_argument("--wavelength-nm", type=float, default=355.0)
    parser.add_argument("--scattering-angle-deg", type=float, default=180.0)
    parser.add_argument("--freq-min-ghz", type=float, default=-12.0)
    parser.add_argument("--freq-max-ghz", type=float, default=12.0)
    parser.add_argument("--n-points", type=int, default=2401)
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    pressure_pa = args.pressure_pa if args.pressure_pa is not None else args.pressure_hpa * 100.0
    wavelength_m = args.wavelength_nm * 1e-9
    frequency_hz = np.linspace(args.freq_min_ghz * 1e9, args.freq_max_ghz * 1e9, args.n_points)

    rb = pan_tenti_s6_spectrum(
        frequency_hz=frequency_hz,
        pressure_pa=pressure_pa,
        temperature_k=args.temperature_k,
        wavelength_m=wavelength_m,
        scattering_angle_deg=args.scattering_angle_deg,
    )

    OUT_DIR.mkdir(exist_ok=True)
    tag = args.tag or f"{args.temperature_k:g}K_{pressure_pa / 100:g}hPa_{args.wavelength_nm:g}nm"
    safe_tag = tag.replace(".", "p").replace(" ", "_")
    out_png = OUT_DIR / f"pan_s6_rb_spectrum_{safe_tag}.png"
    out_txt = OUT_DIR / f"pan_s6_rb_spectrum_{safe_tag}.txt"
    out_csv = OUT_DIR / f"pan_s6_rb_spectrum_{safe_tag}.csv"

    fig, ax = plt.subplots(figsize=(9.5, 5.2), constrained_layout=True)
    ax.plot(rb.frequency_hz / 1e9, rb.spectrum_hz / np.nanmax(rb.spectrum_hz), color="tab:green", lw=1.8)
    ax.set_xlabel("Frequency offset (GHz)")
    ax.set_ylabel("RB spectrum (peak-normalized)")
    ax.set_title(
        f"Pan/Smith Tenti S6 RB spectrum: T={args.temperature_k:g} K, "
        f"P={pressure_pa / 100:g} hPa, lambda={args.wavelength_nm:g} nm"
    )
    ax.grid(True, alpha=0.25)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)

    np.savetxt(
        out_csv,
        np.column_stack([rb.frequency_hz, rb.spectrum_hz, rb.raw_spontaneous, rb.raw_coherent, rb.xi]),
        delimiter=",",
        header="frequency_hz,spectrum_hz_normalized,raw_spontaneous,raw_coherent,xi",
        comments="",
    )

    lines = [
        "model = Pan/Smith crbs6.m Python port",
        f"pressure_pa = {pressure_pa}",
        f"pressure_hpa = {pressure_pa / 100.0}",
        f"temperature_k = {args.temperature_k}",
        f"wavelength_nm = {args.wavelength_nm}",
        f"scattering_angle_deg = {args.scattering_angle_deg}",
        f"molecular_mass_kg = {M_AIR_KG}",
        f"dynamic_viscosity_pa_s = {rb.dynamic_viscosity}",
        f"bulk_viscosity_pa_s = {rb.bulk_viscosity}",
        f"thermal_conductivity_w_m_k = {rb.thermal_conductivity}",
        f"q_m_inv = {rb.q}",
        f"v0_m_s = {rb.v0}",
        f"y = {rb.y}",
        f"rlx_int = {rb.rlx_int}",
        f"eukenf = {rb.eukenf}",
        f"area_normalized = {np.trapezoid(rb.spectrum_hz, rb.frequency_hz)}",
        f"fwhm_GHz = {fwhm_hz(rb.frequency_hz, rb.spectrum_hz) / 1e9}",
        f"plot = {out_png}",
        f"csv = {out_csv}",
    ]
    out_txt.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
