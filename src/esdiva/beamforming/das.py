"""Delay-and-sum (DAS) beamforming of pulse-echo channel data, RF or IQ.

The `DAS` and `RF2IQ` functions were inspired by the work of D. Garcia and colleagues
on the MUST toolbox (https://www.biomecardio.com/MUST/) and in the paper "So you think
you can DAS? A viewpoint on delay-and-sum beamforming" (Perrot et al., Ultrasonics 111,
106309, 2021).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import numpy.typing as npt
from numba import njit, prange

from esdiva.utilities import to_dB


def DAS_focused_scanline(
    rf: npt.NDArray[np.floating],
    coords: dict,
    rx,
    focus_mm: list[float],
    c: float = 1540.0,
) -> npt.NDArray[np.float32]:
    """Delay-and-sum beamformer for a single focused scanline.

    Applies per-channel RX travel-time delays to align echoes from `focus_mm`
    and sums across all receive elements.  Suitable for static focused TX
    where transmit delays are already encoded in the RF data by `Reception`.

    Use this when you already have per-channel RF (e.g. from `pulse_echo_rf`) and
    want to beamform it externally. To build a focused line directly, prefer
    `Reception.scan_focusline`, which sums on receive inside the SIR kernel (one
    FFT pair, corner-time-resolution focus) instead of interpolating sampled RF.

    The delay for element *e* is ``Δt_e = (|r_f − r_e| − |r_f − r_ref|) / c``,
    where *r_ref* is the centre element position.  A positive Δt means the
    echo arrives later in that channel; the interpolation reads ahead by
    ``Δt / dt`` samples to re-align it.

    Parameters
    ----------
    rf : numpy.ndarray
        Raw channel RF data, shape ``(E_rx, Nt)`` (channels, time), as returned
        by `Reception`.
    coords : dict
        Timing info with keys ``"t0"`` (float, seconds) and ``"dt"``
        (float, seconds), as returned by `Reception`.
    rx : TransducerBase
        Receive transducer.  ``rx.element_centers`` provides element positions
        in metres, shape ``(E_rx, 3)``.
    focus_mm : list[float]
        Focal point ``[x, y, z]`` in mm for this scanline.
    c : float, default 1540.0
        Speed of sound (m/s).

    Returns
    -------
    numpy.ndarray
        Beamformed RF line, shape ``(Nt,)``, dtype float32.
    """
    focus_m = np.asarray(focus_mm, dtype=np.float64) * 1e-3
    dt = float(coords["dt"])

    rx_centers = rx.element_centers.astype(np.float64)  # (E_rx, 3) in metres
    dist_rx = np.linalg.norm(rx_centers - focus_m[np.newaxis, :], axis=1)  # (E_rx,)
    t_rx = dist_rx / c

    center_idx = rx_centers.shape[0] // 2
    delta_t = t_rx - t_rx[center_idx]  # positive = echo arrives later in that channel

    Nt = rf.shape[1]  # rf is (E_rx, Nt)
    sample_idx = np.arange(Nt, dtype=np.float64)
    rf_das = np.zeros(Nt, dtype=np.float64)

    for e in range(rf.shape[0]):
        # Echo from focus is at sample (i + Δt/dt) in channel e relative to
        # the centre channel at sample i.  Read ahead to align.
        rf_das += np.interp(
            sample_idx + delta_t[e] / dt,
            sample_idx,
            rf[e, :].astype(np.float64),
            left=0.0,
            right=0.0,
        )

    return rf_das.astype(np.float32)


@njit(inline="always", fastmath=True, cache=True)
def _seg2(dx, dy, dz, bx, by, bz, half):
    """Squared distance from a segment (centre ± half·b) to a point offset (dx, dy, dz)
    from its centre; a point when half = 0."""
    along = dx * bx + dy * by + dz * bz
    beyond = max(abs(along) - half, 0.0)
    return max(dx * dx + dy * dy + dz * dz - along * along + beyond * beyond, 0.0)


@njit(inline="always", fastmath=True, cache=True)
def _element_path(dx, dy, dz, bx, by, bz, half, nx, ny, nz, off, rc):
    """Path (m) of an element's wave to a point offset (dx, dy, dz) from its centre.

    The echo peaks at the face point whose normal looks at the point (stationary
    phase). A flat element: its centre, or for a long one (a bar) its nearest
    point. A lensed element: its wave passes its lens center, `off` along the
    normal n, at time rc/c (rc = c × lens delay, signed): path = d + rc, or rc − d
    while still converging to a focus (d: distance to the lens center).
    """
    dx, dy, dz = dx - off * nx, dy - off * ny, dz - off * nz
    d = np.sqrt(_seg2(dx, dy, dz, bx, by, bz, half))
    if rc > 0.0 and dx * nx + dy * ny + dz * nz < 0.0:
        return rc - d
    return d + rc


@njit(parallel=True, fastmath=True, cache=True)
def _transmit_times(
    px,  # (Npix,) pixel x (m)
    py,  # (Npix,) pixel y (m)
    pz,  # (Npix,) pixel z (m)
    tx_start,  # (Nev + 1,) event e fires elements tx_start[e]:tx_start[e + 1]
    tx_x,  # (Σ active,) firing element x (m)
    tx_y,  # (Σ active,) firing element y (m)
    tx_z,  # (Σ active,) firing element z (m)
    tx_bx,  # (Σ active,) bar long axis x (unit; 0 for a point element)
    tx_by,  # (Σ active,) bar long axis y
    tx_bz,  # (Σ active,) bar long axis z
    tx_half,  # (Σ active,) half bar length (m; 0 for a point element)
    tx_nx,  # (Σ active,) element normal x (unit, into the medium)
    tx_ny,  # (Σ active,) element normal y
    tx_nz,  # (Σ active,) element normal z
    tx_off,  # (Σ active,) virtual source offset along the normal (m; 0 if flat)
    tx_rc,  # (Σ active,) signed wavefront radius (m; 0 if flat)
    tx_tau,  # (Σ active,) firing time of each element in the data's time frame (s)
    use_vs,  # (Nev,) True: virtual-source model (event gave "virtual_source_mm")
    vs_x,  # (Nev,) virtual source x (m)
    vs_y,  # (Nev,) virtual source y (m)
    vs_z,  # (Nev,) virtual source z (m)
    vs_line,  # (Nev, 4) long axis and half length of the firing elements (zeros: point)
    ax_x,  # (Nev,) beam axis x of the transmitting array (unit, its own +z)
    ax_y,  # (Nev,) beam axis y
    ax_z,  # (Nev,) beam axis z
    t_ref,  # (Nev,) time the wave passes the virtual source (s)
    c,  # speed of sound (m/s)
):
    """Time (s) the transmitted wave of each event reaches each pixel, (Nev, Npix)."""
    n_ev = use_vs.size
    t_tx = np.empty((n_ev, px.size))
    for p in prange(px.size):  # ty: ignore[not-iterable]
        x, y, z = px[p], py[p], pz[p]
        for e in range(n_ev):
            if use_vs[e]:
                # Virtual source: the wave converges to it, then diverges from it.
                # Before or after it is judged along the array's own beam axis, so
                # a tilted or moved probe works too.
                # Long elements (row-column bars) focus on a line along them, not
                # on a point: the same element model measures the distance to it.
                rx_, ry_, rz_ = x - vs_x[e], y - vs_y[e], z - vs_z[e]
                d_vs = np.sqrt(
                    _seg2(
                        rx_, ry_, rz_, vs_line[e, 0], vs_line[e, 1], vs_line[e, 2],
                        vs_line[e, 3],
                    )
                )  # fmt: skip
                before = rx_ * ax_x[e] + ry_ * ax_y[e] + rz_ * ax_z[e] < 0.0
                t_tx[e, p] = t_ref[e] + (-d_vs if before else d_vs) / c
            else:
                # Each firing element sends a spherical wavelet at its own time; the
                # wave reaches the pixel with the earliest one.
                best = 1e30
                for k in range(tx_start[e], tx_start[e + 1]):
                    path = _element_path(
                        x - tx_x[k], y - tx_y[k], z - tx_z[k],
                        tx_bx[k], tx_by[k], tx_bz[k], tx_half[k],
                        tx_nx[k], tx_ny[k], tx_nz[k], tx_off[k], tx_rc[k],
                    )  # fmt: skip
                    best = min(best, tx_tau[k] + path / c)
                t_tx[e, p] = best
    return t_tx


@lru_cache(maxsize=None)
def _das_kernel(is_iq: bool, planar: bool, use_hann: bool, use_cf: bool):
    """The receive delay-and-sum kernel, compiled for one combination of options.

    The options are fixed at compile time rather than tested in the loop: a branch
    in the inner loop, even one never taken, made the kernel 3-5x slower (measured
    on a 1024-element matrix), so each combination gets its own lean kernel.

    Frames (the shots of a Doppler packet) share the probe and the pixels, so the
    geometry (aperture test, element path, apodization weight) is computed once per
    pixel, event and element, then every frame is read with it. Frames are the last
    data axis, so those reads sit side by side in memory.
    """

    def kernel(
        data_re,  # (Nev, Erx, Nt, F) float32, RF or the real part of IQ
        data_im,  # (Nev, Erx, Nt, F) float32, imaginary part of IQ (unused for RF)
        rot_c,  # (Nev, Nt, F) cos of the carrier phase 2π·fc·t at each sample time
        rot_s,  # (Nev, Nt, F) sin of the same
        lut_c,  # (M,) cos of the carrier phase over a fraction f of one sample
        lut_s,  # (M,) sin of the same
        t0_ev,  # (Nev, F) time of the first sample of each event of each frame (s)
        dt,  # sample period (s)
        t_tx,  # (Nev, Npix) transmit arrival time at each pixel (s)
        rx_x,  # (Erx,) receive element x (m)
        rx_y,  # (Erx,) receive element y (m)
        rx_z,  # (Erx,) receive element z (m)
        rx_bx,  # (Erx,) bar long axis x (unit; 0 for a point element)
        rx_by,  # (Erx,) bar long axis y
        rx_bz,  # (Erx,) bar long axis z
        rx_half,  # (Erx,) half bar length (m; 0 for a point element)
        rx_nx,  # (Erx,) receive element normal x (unit, into the medium)
        rx_ny,  # (Erx,) receive element normal y
        rx_nz,  # (Erx,) receive element normal z
        rx_off,  # (Erx,) virtual source offset along the normal (m; 0 if flat)
        rx_rc,  # (Erx,) signed wavefront radius (m; 0 if flat)
        px,  # (Npix,) pixel x (m)
        py,  # (Npix,) pixel y (m)
        pz,  # (Npix,) pixel z (m)
        c,  # speed of sound (m/s)
        inv_two_fnum,  # 1/(2·F#): aperture half-width per unit range along the normal
        t_off,  # extra time offset (s)
    ):
        n_ev, n_rx, nt, n_fr = data_re.shape
        n_lut = lut_c.size - 1
        # float64 sums, one per pixel and frame (cast to float32 by the caller).
        acc_re = np.zeros((px.size, n_fr))
        acc_im = np.zeros((px.size, n_fr))
        sum_sq = np.zeros((px.size if use_cf else 1, n_fr))
        n_used = np.zeros((px.size if use_cf else 1, n_fr), dtype=np.int64)
        for p in prange(px.size):  # ty: ignore[not-iterable]
            x, y, z = px[p], py[p], pz[p]
            for e in range(n_ev):
                for r in range(n_rx):
                    # Receive aperture: an element hears the pixel only inside its
                    # cone tan(angle to its normal) <= 1/(2·F#); seen at a steeper
                    # angle it adds noise, not focus. A flat array facing +z (planar)
                    # reduces it to |x − x_e| <= z/(2·F#). A bar measures from its
                    # nearest point, so only the offset across it counts.
                    dx = x - rx_x[r]
                    dy = y - rx_y[r]
                    dz = z - rx_z[r]
                    dist2 = _seg2(dx, dy, dz, rx_bx[r], rx_by[r], rx_bz[r], rx_half[r])
                    if planar:
                        lat2 = dist2 - dz * dz
                        half_ap = dz * inv_two_fnum
                        if dz <= 0.0 or lat2 > half_ap * half_ap:
                            continue
                    else:
                        along = dx * rx_nx[r] + dy * rx_ny[r] + dz * rx_nz[r]
                        half_ap = along * inv_two_fnum
                        lat2 = dist2 - along * along
                        if along <= 0.0 or lat2 > half_ap * half_ap:
                            continue
                    path = _element_path(
                        dx, dy, dz, rx_bx[r], rx_by[r], rx_bz[r], rx_half[r],
                        rx_nx[r], rx_ny[r], rx_nz[r], rx_off[r], rx_rc[r],
                    )  # fmt: skip
                    w = 1.0
                    if use_hann:
                        w = 0.5 + 0.5 * np.cos(
                            np.pi * np.sqrt(max(lat2, 0.0)) / half_ap
                        )
                    s_abs = (t_tx[e, p] + path / c + t_off) / dt  # read time, samples
                    for fr in range(n_fr):
                        s = s_abs - t0_ev[e, fr] / dt
                        i0 = int(np.floor(s))
                        if i0 < 0 or i0 >= nt - 1:
                            continue
                        f = s - i0
                        v_re = (
                            data_re[e, r, i0, fr] * (1.0 - f)
                            + data_re[e, r, i0 + 1, fr] * f
                        )
                        v_im = 0.0
                        if is_iq:
                            v_im = (
                                data_im[e, r, i0, fr] * (1.0 - f)
                                + data_im[e, r, i0 + 1, fr] * f
                            )
                            # RF2IQ removed the carrier e^(j·2π·fc·t) at the absolute
                            # time t; put back its phase at the read time
                            # t0 + (i0 + f)·dt, as (phase at sample i0) x (phase over
                            # the fraction f).
                            k = int(f * n_lut + 0.5)
                            rc, rs = rot_c[e, i0, fr], rot_s[e, i0, fr]
                            cos_p = rc * lut_c[k] - rs * lut_s[k]
                            sin_p = rs * lut_c[k] + rc * lut_s[k]
                            v_re, v_im = (
                                v_re * cos_p - v_im * sin_p,
                                v_re * sin_p + v_im * cos_p,
                            )
                        v_re *= w
                        v_im *= w
                        acc_re[p, fr] += v_re
                        acc_im[p, fr] += v_im
                        if use_cf:
                            sum_sq[p, fr] += v_re * v_re + v_im * v_im
                            n_used[p, fr] += 1
            if use_cf:
                # Coherence factor |Σs|²/(N·Σ|s|²) in [0, 1]: 1 when every channel
                # saw the same in-phase echo (a true reflector), near 0 for clutter.
                for fr in range(n_fr):
                    if n_used[p, fr] > 0 and sum_sq[p, fr] > 0.0:
                        a2 = acc_re[p, fr] ** 2 + acc_im[p, fr] ** 2
                        cf = a2 / (n_used[p, fr] * sum_sq[p, fr])
                        acc_re[p, fr] *= cf
                        acc_im[p, fr] *= cf
        return acc_re, acc_im

    # Each variant needs its own name: Numba's disk cache is keyed by it, and variants
    # sharing one name would load each other's compiled code.
    kernel.__name__ = kernel.__qualname__ = (
        f"_das_kernel_iq{int(is_iq)}_planar{int(planar)}_hann{int(use_hann)}_cf{int(use_cf)}"
    )
    return njit(parallel=True, fastmath=True, cache=True)(kernel)


def _element_model(probe, n: int, c: float) -> npt.NDArray:
    """Each element's shape and lens, (n, 9): long axis (3), half length, normal (3),
    lens-center offset along the normal (m) and c × lens delay (m).

    Read from the patch geometry, the same for every array. An element at least
    twice as long as it is wide is a bar (half length > 0), anything more compact a
    point. A lensed element's wave starts from its lens center (its phase centre);
    an element curved by an elevation lens without one is kept as a point.
    """
    model = np.zeros((n, 9))
    model[:, 4:7] = getattr(probe, "element_normals", [0.0, 0.0, 1.0])
    if not hasattr(probe, "sub_quad_verts"):  # Bare positions: flat point elements.
        return model
    to_center = probe.element_lens_centers - probe.element_centers
    model[:, 7] = np.einsum("ij,ij->i", to_center, model[:, 4:7])
    model[:, 8] = c * probe.element_lens_delays
    if getattr(probe, "elevation_lens_sag", 0) and not model[:, 8].any():
        return model
    verts = np.asarray(probe.sub_quad_verts, dtype=np.float64)  # (patches, 4, 3)
    idx = np.asarray(probe.sub_el_idx)
    for e, centre in enumerate(np.asarray(probe.element_centers, dtype=np.float64)):
        corners = verts[idx == e].reshape(-1, 3) - centre
        axes = np.linalg.svd(corners, full_matrices=False)[2]
        half_long, half_short = np.abs(corners @ axes[:2].T).max(axis=0)
        if half_long >= 2 * half_short:
            model[e, :4] = [*axes[0], half_long]
    return model


def _pixels_m(pixels_mm) -> tuple[npt.NDArray, tuple[int, ...], dict]:
    """Pixel positions (m) as a flat (N, 3) array, the image shape, and the axes."""
    if isinstance(pixels_mm, dict):
        axes = {
            f"{k}_mm": np.arange(
                float(pixels_mm[f"{k}_extent"][0]),
                float(pixels_mm[f"{k}_extent"][1]),
                float(pixels_mm[f"d{k}"]),
            )
            for k in "xyz"
        }
        grid = np.meshgrid(axes["x_mm"], axes["y_mm"], axes["z_mm"], indexing="ij")
        points = np.stack(grid, axis=-1)
    else:
        points = np.asarray(pixels_mm, dtype=np.float64)
        if points.shape[-1] != 3:
            raise ValueError("pixels_mm must be a grid dict or an (..., 3) array.")
        axes = {f"{k}_mm": points[..., i] for i, k in enumerate("xyz")}
    return points.reshape(-1, 3) * 1e-3, points.shape[:-1], axes


def DAS(
    data: npt.NDArray,
    coords: dict,
    tx,
    rx,
    pixels_mm,
    events: list[dict] | None = None,
    *,
    c: float = 1540.0,
    fnum: float = 1.0,
    rx_apodization: str = "hann",
    coherence_weight: bool = False,
    t_offset_s: float = 0.0,
) -> tuple[npt.NDArray, dict]:
    """Delay-and-sum (DAS) beamforming of RF or IQ channel data, for any transmit.

    After a transmit, every element has recorded the echoes of the whole medium.
    To know how bright a pixel r is, ask *when would an echo from r reach element
    e?* That is the time the transmitted wave takes to reach r, plus the time the
    echo takes to come back to e:

        τ(r, e) = t_tx(r) + |r − r_e| / c

    DAS reads every channel at that time (linear interpolation between samples)
    and adds the readings. If a scatterer sits at r, they are all the same echo,
    in phase, and add up; elsewhere they partly cancel.

    **Transmit time, from the delays.** Each firing element sends a small
    spherical wave at its own firing time τ_k; the transmitted wave reaches the
    pixel with the earliest of them:

        t_tx(r) = min over firing elements k of ( τ_k + |r − r_k| / c )

    For plane waves, diverging waves and single-element firings it is exactly the
    arrival of the wavefront the delays build, so the events need only the delays
    you simulated with. The firing elements are those with a non-zero apodization (a negative
    weight inverts the pulse, it does not silence the element).

    **Focused transmits: give the focus.** Beyond a focus the wavefront is the
    *latest* wavelet, not the earliest, so the rule above places deep points too
    deep (measured: +0.3 mm on the axis 8 mm past a 20 mm focus). Add
    `"virtual_source_mm": [x, y, z]` to the event: the wave then converges to that
    point and diverges from it (the virtual-source model), t_tx = t_ref ∓ |r − r_vs|/c
    before / beyond it along the array's beam axis, with t_ref fitted to the delays.
    A source behind the array gives the same diverging wave as the rule above.
    Positions (pixels, `virtual_source_mm`) are world coordinates; "in front of"
    and "behind" are judged in the array's own frame, so a moved or aimed probe
    (`transform`, `aim`) beamforms like one at rest.

    **RF or IQ.** RF in, RF image out. Complex IQ in (from
    [RF2IQ][esdiva.beamforming.RF2IQ]), complex IQ image out: IQ has lost the
    carrier, so each reading is multiplied by e^(+j 2π fc τ), the carrier phase at
    its read time, with `fc = coords["f_demod"]`, the frequency `RF2IQ` mixed with
    (often, but not always, the probe's centre frequency). Without it the channels would
    add with scattered phases and the focus would be lost. The magnitude of the IQ
    image is the B-mode envelope; its phase is what Doppler uses. Because the
    carrier phase is back, the image oscillates along depth like an analytic RF
    signal (one depth step dz turns the phase by about 2π·f·2dz/c).

    **Receive aperture (F-number).** An element hears a pixel only if the pixel
    sits inside its acceptance cone, tan(angle to the element normal) ≤ 1/(2·F#),
    optionally Hann-tapered across the cone. For a flat array facing +z this is the
    usual |x − x_e| ≤ z/(2·F#); on a convex (or any curved or moved) array each
    element uses its own normal (`rx.element_normals`).

    **Element shape.** An echo peaks where the element face looks straight at the
    pixel (stationary phase). A compact flat element hears from its centre. One at
    least twice as long as wide (the elevation of a linear array, a column of a
    row-column array) hears from its point nearest the pixel; in the imaging plane
    of a linear or convex array (y = 0) both give the same path. A lensed element
    (a lens cap) sends its wave from its phase centre `element_lens_centers`
    (r_c), which it passes at `element_lens_delays` (τ_c): the wave reaches r at
    τ_c + |r − r_c|/c, or τ_c − |r − r_c|/c while still converging to a focus. The
    phase centre comes from the element's own field, so the carrier phases of all
    channels line up even for a non-spherical cap (on a 252-cap matrix with a
    dimpled lens: 5–14 % narrower lateral spot and the 0.3–0.4 mm depth error removed,
    against the cap's centre of curvature). An element with an elevation lens but
    no lens center is kept as a point. All of it is read from the probe, so a
    `RowColumnAddressedTransducer`'s `.columns` and `.rows` need nothing special.

    **Pixels.** A regular grid dict, or any array of points: a polar (sector) grid
    for a convex or phased array, a line, a single point.

    Time convention: element k fires at `delays_k − max(delays)` in the data's time
    frame, and an echo peaks at its geometric round-trip time against `coords["t0"]`,
    which is how eSDIva's reception simulators return their RF.

    Parameters
    ----------
    data : numpy.ndarray
        Channel data `(events, channels, time)`, RF (real) or IQ (complex), as
        returned by `Reception.sequence_rf` or `RF2IQ`. A leading frame axis
        `(frames, events, channels, time)` gives one image per frame (a Doppler
        packet: one image per shot); the delays are computed once and every frame
        is read with them. `coords["t0_per_event"]` may then hold
        one value per event of every frame, frame after frame (as `sequence_rf`
        returns for a packet fired as one sequence).
    coords : dict
        Timing of `data`: `"dt"` (s), `"t0"` or `"t0_per_event"` (s), and
        `"f_demod"` (Hz, the demodulation frequency) for IQ data. The `coords`
        returned by the simulator or by `RF2IQ`.
    tx : TransducerBase
        The transmitting array, as given to `Reception`: its element positions
        place the firing elements of each event.
    rx : TransducerBase
        The receiving array, as given to `Reception` (the same object or a copy of
        `tx` for a classic probe): its element positions and normals, in the order
        of the data channels.
    pixels_mm : dict or numpy.ndarray
        Where to image, in mm: a grid dict `{"x_extent": [x0, x1], "y_extent": ...,
        "z_extent": ..., "dx": ..., "dy": ..., "dz": ...}` (same convention as the
        simulators' field grids), or any array of points of shape `(..., 3)`.
    events : list[dict], optional
        One dict per event, as fed to `sequence_rf`: `"delays"` `(E_tx,)` (s; zeros
        if absent) and `"apodization"` `(E_tx,)` (all ones if absent). For a focused
        transmit add `"virtual_source_mm"` `[x, y, z]`, the focus. Other keys are
        ignored. Default: one event, the current `tx.delays` and `tx.apodization`
        (as `Reception.pulse_echo_rf` fires).
    c : float, default: 1540.0
        Speed of sound (m/s).
    fnum : float, default: 1.0
        Receive F-number: the elements within z/(2·`fnum`) of the pixel across the
        beam are summed. On a convex array it sets each element's acceptance angle
        (as MUST does, so images stay interchangeable), which keeps fewer side
        elements than the transmit F/D of `compute_apodization` (aperture width along
        the arc): the effective receive F-number is larger.
    rx_apodization : {'hann', 'rect'}, default: 'hann'
        Weight of the elements inside the receive aperture.
    coherence_weight : bool, default: False
        Multiply each pixel by its aperture coherence factor |Σs|² / (N·Σ|s|²): 1
        for an in-phase reflector, near 0 for incoherent clutter.
    t_offset_s : float, default: 0.0
        Extra delay added to every read time (s). Zero for eSDIva data; use it for
        RF whose time axis still carries the pulse lag (raw Field II `calc_scat`)
        or a system delay.

    Returns
    -------
    image : numpy.ndarray
        Beamformed image, summed over the events of each frame: float32 for RF,
        complex64 for IQ. Shape `(Nx, Ny, Nz)` for a grid dict, the shape of the
        points for an array, with a leading frame axis if `data` has one.
    axes : dict
        `"x_mm"`, `"y_mm"`, `"z_mm"`: the grid axes, or the coordinates of each
        point.

    Raises
    ------
    ValueError
        If `rx_apodization` is unknown, `data` does not have 3 or 4 axes, the
        event or channel count mismatches, an event fires no element, or IQ data
        comes without `coords["f_demod"]`.
    """
    if rx_apodization not in ("hann", "rect"):
        raise ValueError("rx_apodization must be 'hann' or 'rect'.")
    if events is None:
        events = [{"delays": tx.delays, "apodization": tx.apodization}]
    data = np.asarray(data)
    has_frames = data.ndim == 4
    if data.ndim == 3:
        data = data[None]
    if data.ndim != 4:
        raise ValueError(f"data must be (events, channels, time), got {data.shape}.")
    n_fr = data.shape[0]
    n_ev = len(events)
    if data.shape[1] != n_ev:
        raise ValueError(f"data has {data.shape[1]} events but {n_ev} events dicts.")
    is_iq = np.iscomplexobj(data)
    if is_iq and "f_demod" not in coords:
        raise ValueError('IQ data needs coords["f_demod"], set by RF2IQ.')
    el = np.asarray(tx.element_centers, dtype=np.float64)  # (E_tx, 3) m, firing
    rx_el = np.asarray(rx.element_centers, dtype=np.float64)  # (E_rx, 3) m, listening
    tx_model = _element_model(tx, len(el), c)
    rx_model = _element_model(rx, len(rx_el), c)
    if data.shape[2] != len(rx_el):
        raise ValueError(f"data has {data.shape[2]} channels but rx has {len(rx_el)}.")

    tx_pos, tx_bar, tx_tau, tx_start = [], [], [], [0]
    use_vs = np.zeros(n_ev, dtype=np.bool_)
    vs = np.zeros((n_ev, 3))
    vs_line = np.zeros((n_ev, 4))
    t_ref = np.zeros(n_ev)
    # The transmitting array's beam axis (its own +z) in world coordinates.
    axis = np.asarray(getattr(tx, "beam_axis", [0.0, 0.0, 1.0]), dtype=np.float64)
    for i, ev in enumerate(events):
        delays = np.asarray(ev.get("delays", np.zeros(len(el))), np.float64)
        apod = np.asarray(ev.get("apodization", np.ones(len(el))), np.float64)
        if delays.shape != (len(el),) or apod.shape != (len(el),):
            raise ValueError(
                f"event {i}: delays {delays.shape} and apodization {apod.shape} must "
                f"have one value per tx element ({len(el)},)."
            )
        active = apod != 0
        if not active.any():
            raise ValueError(f"event {i}: apodization silences every element.")
        # The simulator's time axis has the transmit bulk delay max(delays) removed.
        tau = (delays - delays.max())[active]
        tx_tau.append(tau)
        tx_pos.append(el[active])
        tx_bar.append(tx_model[active])
        if "virtual_source_mm" in ev:
            use_vs[i] = True
            vs[i] = np.asarray(ev["virtual_source_mm"], dtype=np.float64) * 1e-3
            vs_line[i] = tx_model[active][0, :4]
            # Each firing element's wave starts from its lens center at its lens
            # delay (rc/c; the centre at 0 for a flat element). Distance d from
            # there to the source (rc = 0: geometry only).
            model = tx_model[active]
            d = np.array([_element_path(*(vs[i] - r), *m[:8], 0.0)
                          for r, m in zip(el[active], model)])  # fmt: skip
            start = tau + model[:, 8] / c
            # Time the wave passes the source, fitted to the delays: a focused wave
            # (source in front of the array) reaches it d/c after leaving each
            # element; a diverging one (source behind) passed it d/c before.
            in_front = (vs[i] - el[active].mean(axis=0)) @ axis > 0
            sign = 1.0 if in_front else -1.0
            t_ref[i] = (start + sign * d / c).mean()
        tx_start.append(tx_start[-1] + int(active.sum()))
    tx_pos = np.concatenate(tx_pos)
    tx_bar = np.concatenate(tx_bar)

    # Time of the first sample, (events, frames): one value for all, one per event,
    # or one per event of every frame, frame after frame (a packet fired as one
    # sequence).
    t0 = np.asarray(coords.get("t0_per_event", coords.get("t0")), dtype=np.float64)
    if t0.size == n_fr * n_ev:
        t0_ev = np.ascontiguousarray(t0.reshape(n_fr, n_ev).T)
    else:
        t0_ev = np.ascontiguousarray(np.broadcast_to(t0.reshape(-1, 1), (n_ev, n_fr)))
    normals = rx_model[:, 4:7]
    planar = bool(np.allclose(normals, [0.0, 0.0, 1.0], atol=1e-6))
    points, shape, axes = _pixels_m(pixels_mm)
    px, py, pz = (np.ascontiguousarray(points[:, k]) for k in range(3))
    t_tx = _transmit_times(
        px,
        py,
        pz,
        np.asarray(tx_start, dtype=np.int64),
        *(np.ascontiguousarray(tx_pos[:, k]) for k in range(3)),
        *(np.ascontiguousarray(tx_bar[:, k]) for k in range(9)),
        np.concatenate(tx_tau),
        use_vs,
        *(np.ascontiguousarray(vs[:, k]) for k in range(3)),
        vs_line,
        *(np.full(n_ev, axis[k]) for k in range(3)),
        t_ref,
        float(c),
    )
    dt = float(coords["dt"])
    # Frames last: (events, channels, time, frames).
    data = data.transpose(1, 2, 3, 0)
    data_re = np.ascontiguousarray(data.real, dtype=np.float32)
    data_im = np.ascontiguousarray(data.imag, dtype=np.float32) if is_iq else data_re
    # Carrier phase tables for IQ: at every sample time, and over a fraction of a
    # sample (2049 steps: at most 1.5 mrad of phase error for fs >= 2·fc).
    wc = 2 * np.pi * float(coords.get("f_demod", 0.0))
    n_t = data.shape[2] if is_iq else 1  # RF never reads the tables.
    phase = wc * (t0_ev[:, None, :] + (np.arange(n_t) * dt)[None, :, None])
    fraction = wc * dt * np.linspace(0.0, 1.0, 2049)
    kernel = _das_kernel(
        is_iq, planar, rx_apodization == "hann", bool(coherence_weight)
    )
    out_re, out_im = kernel(
        data_re,
        data_im,
        np.cos(phase),
        np.sin(phase),
        np.cos(fraction),
        np.sin(fraction),
        t0_ev,
        dt,
        t_tx,
        *(np.ascontiguousarray(rx_el[:, k]) for k in range(3)),
        *(np.ascontiguousarray(rx_model[:, k]) for k in range(9)),
        px,
        py,
        pz,
        float(c),
        1.0 / (2.0 * float(fnum)),
        float(t_offset_s),
    )
    image = (out_re + 1j * out_im).astype(np.complex64) if is_iq else out_re
    image = image if is_iq else image.astype(np.float32)
    image = image.T.reshape((n_fr, *shape))  # (frames, pixels) back to the grid
    return (image if has_frames else image[0]), axes


def envelope_db(
    data: npt.NDArray,
    vmin: float | None = None,
    axis: int = -1,
) -> npt.NDArray[np.float64]:
    """Log-compressed envelope (dB, peak = 0 dB) of IQ or RF data.

    The envelope is the slow amplitude under the echo oscillation: the magnitude of
    complex IQ (from `RF2IQ` or `DAS` on IQ), or, for real RF, the magnitude of its
    analytic signal (Hilbert transform along time or depth).

    Parameters
    ----------
    data : numpy.ndarray
        Complex IQ, or real RF with time (or depth) along `axis`.
    vmin : float, optional
        Minimum linear amplitude floor before log conversion (fraction of peak).
        ``None`` defaults to ``1e-20`` (no effective floor). To clip at −60 dB,
        pass ``vmin=10**(-60/20)`` ≈ ``0.001``.
    axis : int, default: -1
        Time (or depth) axis of real RF, the last one in eSDIva's RF and images.
        Ignored for IQ.

    Returns
    -------
    numpy.ndarray
        Envelope in dB, same shape as `data`.
    """
    from scipy.signal import hilbert

    data = np.asarray(data)
    if not np.iscomplexobj(data):
        data = hilbert(data.astype(np.float64), axis=axis)
    return to_dB(np.abs(data), vmin=vmin)
