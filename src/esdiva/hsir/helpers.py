"""Shared helpers for the far-field rectangular-patch SIR kernels.

Holds the geometry pieces every SIR engine in this package needs, so the
temporal (`sir_temporal.py`) and spectral (`sir_spectral.py`) kernels do not each carry
their own copy:

- `_compute_rectangle_SIR_params` — the trapezoidal SIR of a single rectangular patch
  (corner times + plateau height), the atom every kernel evaluates per patch.
- `identity_tangents` / `pack_tangents` — build and pack the per-patch local frame
  (in-plane unit vectors) the kernels project the field-point direction onto.
"""

import numpy as np
from numba import njit

# 1/2π as float32: the trapezoid plateau scales the patch area by 1/2π (the SIR
# normalisation). float32 keeps the constant in the same precision as the patch
# coordinates the kernels run in, so no silent float64 promotion mid-kernel.
_inv_2pi = np.float32(1.0 / (2.0 * np.pi))


@njit(inline="always")
def _compute_rectangle_SIR_params(wx, wy, ux, uy, dist, inv_c, apod, delay, dt):
    """Trapezoidal SIR corner times and plateau height for one rectangular patch.

    The spatial impulse response of a small rectangle, seen from a field point in the
    far field, is a trapezoid in time: it rises from `t1`, plateaus between `t2` and
    `t3`, and falls to zero at `t4`. The plateau height `h_max` carries the patch area.

    Parameters
    ----------
    wx, wy : float
        Patch widths in the two in-plane directions (metres).
    ux, uy : float
        Direction cosines from patch centre to field point along the patch in-plane axes
        (dimensionless, already divided by distance) — the `u`/`v` projections of the
        unit vector, not position deltas.
    dist : float
        Distance from patch centre to field point (metres).
    inv_c : float
        Inverse speed of sound 1/c (s/m).
    apod : float
        Apodization weight for this patch.
    delay : float
        Time delay applied to this patch (seconds).
    dt : float
        Time step 1/fs (seconds); the two edge-crossing durations are clamped to it so a
        sub-sample patch still spans at least one bin.

    Returns
    -------
    t1, t2, t3, t4 : float
        Trapezoid corner times (seconds): onset, plateau start, plateau end, offset.
    h_max : float
        Trapezoid plateau height (the patch-area-weighted SIR amplitude).
    """
    xp_abs = abs(ux) * wx * inv_c
    yp_abs = abs(uy) * wy * inv_c
    Dt1 = min(xp_abs, yp_abs)  # shorter edge crossing.
    Dt2 = max(xp_abs, yp_abs)  # longer edge crossing.
    if Dt1 < dt:
        Dt1 = dt
    if Dt2 < dt:
        Dt2 = dt
    area = (wx * wy * _inv_2pi) / dist
    t1 = dist * inv_c - 0.5 * (Dt1 + Dt2) + delay  # first corner time-of-flight.
    t2 = t1 + Dt1
    t3 = t1 + Dt2
    t4 = t1 + Dt1 + Dt2
    h_max = area * apod / Dt2
    return t1, t2, t3, t4, h_max


def identity_tangents(M):
    """Flat-patch local frames for M patches: u = (1,0,0), v = (0,1,0).

    Used when a transducer surface is planar and its patches share the global x/y axes
    as their in-plane directions, so no per-patch tilt has to be supplied.

    Parameters
    ----------
    M : int
        Number of patches.

    Returns
    -------
    eu : (M, 3) numpy.ndarray
        Per-patch u unit vectors, all ``(1, 0, 0)`` (float32).
    ev : (M, 3) numpy.ndarray
        Per-patch v unit vectors, all ``(0, 1, 0)`` (float32).
    """
    eu = np.zeros((M, 3), dtype=np.float32)
    ev = np.zeros((M, 3), dtype=np.float32)
    eu[:, 0] = 1.0
    ev[:, 1] = 1.0
    return eu, ev


def pack_tangents(eu, ev):
    """Pack (M,3) in-plane unit-vector pairs into one contiguous (M, 6) float32 array.

    The kernels read the patch frame as a single contiguous row per patch (columns 0-2
    the u-tangent, 3-5 the v-tangent); fewer array arguments also eases Numba's parfor
    alias analysis.

    Parameters
    ----------
    eu : (M, 3) numpy.ndarray
        Per-patch u (in-plane width direction) unit vectors.
    ev : (M, 3) numpy.ndarray
        Per-patch v (in-plane height direction) unit vectors.

    Returns
    -------
    (M, 6) numpy.ndarray
        Contiguous float32 patch frames, u-tangent then v-tangent per row.
    """
    tangents = np.empty((eu.shape[0], 6), dtype=np.float32)
    tangents[:, :3] = eu
    tangents[:, 3:] = ev
    return np.ascontiguousarray(tangents)
