"""Causal power-law attenuation transfer functions and distance helpers.

Standalone module — no dependency on Emission or Reception.  Both import
from here.

Models frequency-dependent tissue attenuation as a power law ``α(ω) = α₀·|ω|^y``
together with its causal Kramers-Kronig phase dispersion (Szabo 1994; Holm 2019), so
the transfer function both damps and correctly delays each frequency — a non-causal
amplitude-only form would produce pre-echo precursors.

Notes
-----
**Unit convention**

* User-facing: ``alpha0`` in dB/(MHz^y·cm) — matches clinical literature.
* Internal: ``alpha0`` in Np/(Hz^y·m) — convert via ``convert_alpha0_to_nepers``.

**Attenuation model**

Causal power-law (Szabo 1994, Holm 2019).  Always includes Kramers-Kronig
dispersion — cost is zero, accuracy is strictly better than non-causal.

Frequency convention: formulas use linear frequency f [Hz], not angular
frequency omega.  The ``causal_attenuation_tf`` unit conversion uses
f-convention (no 2pi factor in the exponent), matching the dB/(MHz^y·cm)
user unit.
"""

import numpy as np
from numba import njit


# ---------------------------------------------------------------------------
# Unit conversion
# ---------------------------------------------------------------------------


def convert_alpha0_to_nepers(alpha0_dB: float, y: float) -> float:
    """Convert attenuation coefficient from dB/(MHz^y·cm) to Np/(Hz^y·m).

    Parameters
    ----------
    alpha0_dB : float
        Attenuation in dB/(MHz^y·cm) (user-facing unit).
    y : float
        Power-law exponent.

    Returns
    -------
    float
        Attenuation coefficient in Np/(Hz^y·m).

    Notes
    -----
    Conversion:
    ``alpha0_neper = alpha0_dB * 100 / (20 * log10(e) * 1e6^y)``

    * ``100``: 1/cm → 1/m (100 cm = 1 m).
    * ``20 * log10(e) ≈ 8.686``: dB → Np (1 Np = 8.686 dB).
    * ``(1e6)^y``: MHz^y → Hz^y.
    """
    return float(alpha0_dB) * 100.0 / (20.0 * np.log10(np.e) * (1e6 ** float(y)))


# ---------------------------------------------------------------------------
# Core transfer function
# ---------------------------------------------------------------------------


def causal_attenuation_tf(
    freqs_hz: np.ndarray,
    distances_m: np.ndarray,
    alpha0_dB: float,
    y: float,
    f0_hz: float,
) -> np.ndarray:
    """Causal power-law attenuation transfer function H_att(f, d).

    Absorption times Kramers–Kronig dispersion. The dispersion phase is referenced at
    ``f₀`` so the phase speed at ``f₀`` equals the medium ``c`` used for every geometric
    delay; higher frequencies travel slightly faster (positive dispersion, as in tissue).

    General case (y ≠ 1, Szabo 1994):

    .. code-block:: text

        H(f, d) = exp(-α₀ |f|^y d) · exp(-j α₀ tan(yπ/2) sign(f) (|f|^y − |f| f₀^(y−1)) d)

    Special case (y = 1, O'Donnell 1981 — the y → 1 limit of the above):

    .. code-block:: text

        H(f, d) = exp(-α₀ |f| d) · exp(+j (2α₀/π) f ln(|f|/f₀) d)

    Where α₀ is in Np/(Hz^y·m) (converted internally from dB/(MHz^y·cm)).

    Parameters
    ----------
    freqs_hz : (N_freq,) ndarray
        Frequency array in Hz (e.g. from ``numpy.fft.rfftfreq``).
    distances_m : ndarray, shape (...)
        Propagation distances in metres.  Any leading shape is accepted —
        the function broadcasts to return ``(..., N_freq)``.
    alpha0_dB : float
        Attenuation coefficient in dB/(MHz^y·cm).
        Pass ``0`` or ``None`` for no attenuation (returns all-ones array).
    y : float
        Power-law exponent (tissue: 1.0–1.3).
    f0_hz : float
        Reference frequency in Hz (transducer centre frequency) at which the phase
        speed equals the medium ``c``. Must be positive.

    Returns
    -------
    numpy.ndarray
        Attenuation transfer function H, shape ``(..., N_freq)``,
        complex128.  ``|H| <= 1``.

    Raises
    ------
    ValueError
        If attenuation is enabled and ``f0_hz <= 0``.

    Notes
    -----
    * DC (f = 0): H = 1 (no attenuation at zero frequency — correct limit).
    * ``alpha0_dB = 0``: H = 1 everywhere (identity).
    """
    if alpha0_dB is None or alpha0_dB == 0:
        freqs = np.asarray(freqs_hz, dtype=np.float64)
        dist = np.asarray(distances_m, dtype=np.float64)
        return np.ones((*dist.shape, freqs.shape[0]), dtype=np.complex128)
    if not f0_hz > 0:
        raise ValueError(f"f0_hz must be positive, got {f0_hz}.")

    alpha0 = convert_alpha0_to_nepers(float(alpha0_dB), float(y))
    freqs = np.asarray(freqs_hz, dtype=np.float64)  # (N_freq,)
    dist = np.asarray(distances_m, dtype=np.float64)  # (...)
    freq_abs = np.abs(freqs)  # (N_freq,)

    # Broadcast: dist[..., np.newaxis] * freq_term[np.newaxis, ...]
    dist_e = dist[..., np.newaxis]  # (..., 1)

    if abs(float(y) - 1.0) < 1e-10:
        # Special case y = 1: logarithmic K-K dispersion (O'Donnell 1981).
        f0 = float(f0_hz)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_ratio = np.where(freq_abs > 0.0, np.log(freq_abs / f0), 0.0)
        absorption = np.exp(-alpha0 * freq_abs * dist_e)
        phase = (2.0 * alpha0 / np.pi) * freqs * log_ratio * dist_e
        H = absorption * np.exp(1j * phase)
    else:
        # General case y ≠ 1: Szabo 1994.
        freq_pow_y = freq_abs ** float(y)  # (N_freq,)
        absorption = np.exp(-alpha0 * freq_pow_y * dist_e)  # (..., N_freq)
        tan_term = np.tan(float(y) * np.pi / 2.0)
        # The −|f|·f0^(y−1) term is a pure delay that pins the phase speed at f0 to c.
        disp = freq_pow_y - freq_abs * float(f0_hz) ** (float(y) - 1.0)
        phase = -alpha0 * tan_term * np.sign(freqs) * disp * dist_e
        H = absorption * np.exp(1j * phase)

    return H  # complex128, shape (..., N_freq)


# ---------------------------------------------------------------------------
# Scalar njit form (one frequency, one path) — shared with the SDI kernels
# ---------------------------------------------------------------------------


@njit(inline="always")
def _causal_atten_factor(omega, dist, alpha0_np, y, tan_y, f0_hz, y_is_one):
    """Causal power-law attenuation H_att for one angular frequency over one path.

    Scalar twin of `causal_attenuation_tf`, written for the Numba SDI kernels so the
    analytic one-way spectrum can attenuate each patch's contribution *per path* as it
    is summed (the patch-to-point distance is already in hand). Same physics: a
    band-damping magnitude times a Kramers-Kronig phase that keeps the pulse causal.

    The formulas are stated in linear frequency ``f = ω/2π`` (Hz), matching
    `causal_attenuation_tf`. With absorption coefficient ``α₀`` in Np/(Hz^y·m):

        y ≠ 1 :  H = exp(−α₀|f|^y d) · exp(−j α₀ tan(yπ/2) sign(f) (|f|^y − |f| f₀^(y−1)) d)
        y = 1 :  H = exp(−α₀|f|  d) · exp(+j (2α₀/π) f ln(|f|/f₀) d)   (O'Donnell 1981)

    Parameters
    ----------
    omega : float
        Angular frequency 2πf (rad/s).
    dist : float
        Propagation path length d (metres).
    alpha0_np : float
        Absorption coefficient in Np/(Hz^y·m) (already converted from dB/(MHz^y·cm)
        with `convert_alpha0_to_nepers`).
    y : float
        Power-law exponent.
    tan_y : float
        Precomputed ``tan(yπ/2)`` (ignored on the y = 1 branch; pass any value).
    f0_hz : float
        Reference frequency f₀ (Hz) at which the phase speed equals ``c`` (> 0).
    y_is_one : bool
        True selects the y = 1 logarithmic-dispersion branch.

    Returns
    -------
    complex
        Complex attenuation factor (``|H| ≤ 1``); 1 at f = 0.
    """
    f = omega / (2.0 * np.pi)
    f_abs = abs(f)
    if f_abs == 0.0:
        return complex(1.0, 0.0)
    if y_is_one:
        absorption = np.exp(-alpha0_np * f_abs * dist)
        phase = (2.0 * alpha0_np / np.pi) * f * np.log(f_abs / f0_hz) * dist
    else:
        f_pow_y = f_abs**y
        absorption = np.exp(-alpha0_np * f_pow_y * dist)
        sign_f = 1.0 if f > 0.0 else -1.0
        phase = (
            -alpha0_np * tan_y * sign_f * (f_pow_y - f_abs * f0_hz ** (y - 1.0)) * dist
        )
    return absorption * complex(np.cos(phase), np.sin(phase))


# ---------------------------------------------------------------------------
# Distance computation helpers
# ---------------------------------------------------------------------------


def compute_reception_distances(
    scatterer_positions_m: np.ndarray,
    tx_center_m: np.ndarray,
    rx_element_centers_m: np.ndarray,
) -> np.ndarray:
    """Round-trip distances for per-element Reception attenuation.

    Two-path model:
    ``d_total[p, e] = |r_s_p - r_tx| + |r_s_p - r_rx_e|``

    TX path is isotropic (same for all RX elements).
    RX path is per-element (each element receives from a different distance).

    Parameters
    ----------
    scatterer_positions_m : (P, 3) ndarray
        Scatterer positions in metres.
    tx_center_m : (3,) ndarray
        TX transducer geometric centre in metres.
    rx_element_centers_m : (E_rx, 3) ndarray
        RX element centre positions in metres (one per element).

    Returns
    -------
    numpy.ndarray
        Total round-trip distance per scatterer-element pair (metres),
        shape ``(P, E_rx)``.  Feed directly into ``causal_attenuation_tf``
        to get H_att of shape ``(P, E_rx, N_freq)``.
    """
    scatterer_positions_m = np.asarray(
        scatterer_positions_m, dtype=np.float64
    )  # (P, 3)
    tx_center_m = np.asarray(tx_center_m, dtype=np.float64)  # (3,)
    rx_element_centers_m = np.asarray(
        rx_element_centers_m, dtype=np.float64
    )  # (E_rx, 3)

    # TX path: (P,)
    d_tx = np.linalg.norm(scatterer_positions_m - tx_center_m, axis=1)

    # RX path: (P, E_rx)
    diff = (
        scatterer_positions_m[:, np.newaxis, :]  # (P, 1, 3)
        - rx_element_centers_m[np.newaxis, :, :]  # (1, E_rx, 3)
    )  # (P, E_rx, 3)
    d_rx = np.linalg.norm(diff, axis=2)  # (P, E_rx)

    return d_tx[:, np.newaxis] + d_rx  # (P, E_rx)
