"""`DAS` on a row-column (RCA) probe: bar elements, 3-D plane-wave imaging.

Two levels: (1) synthetic RF with a delta placed at the analytic two-way delay of
a known point (plane-wave arrival, return to the nearest point of each bar) —
verifies the bar geometry, both orientations and per-event t0; (2) end-to-end
against Reception — verifies the time convention matches the simulator's `t0`.
"""

import warnings

import numpy as np
import pytest
from scipy.signal import hilbert

from esdiva.beamforming import DAS, RF2IQ
from esdiva.reception import Reception
from esdiva.transducers import RowColumnAddressedTransducer

C = 1540.0


def _plane_wave_events(tx, angles_deg):
    events = []
    for a in angles_deg:
        tx.compute_delays(angle_steering_deg=float(a))
        events.append(
            {"delays": tx.delays.copy(), "apodization": np.ones(tx.n_elements)}
        )
    return events


def _delta_rf(point_mm, angles_deg, tx, rx, bar_len_mm, t0_ev, dt, nt=4000):
    """RF with a split-sample delta at each channel's analytic two-way delay:
    plane-wave arrival (u·sinα + z·cosα − ξ_max)/c, then back to the nearest
    point of each receiving bar."""
    p = np.asarray(point_mm, float) * 1e-3
    tx_c, rx_c = tx.element_centers, rx.element_centers
    u_ax = int(np.argmax(np.ptp(tx_c[:, :2], axis=0)))
    half = bar_len_mm * 1e-3 / 2
    rf = np.zeros((len(angles_deg), len(rx_c), nt), np.float32)
    for e, a in enumerate(np.deg2rad(angles_deg)):
        xi_max = (tx_c[:, u_ax] * np.sin(a) + tx_c[:, 2] * np.cos(a)).max()
        t_tx = (p[u_ax] * np.sin(a) + p[2] * np.cos(a) - xi_max) / C
        for r in range(len(rx_c)):
            du = max(0.0, abs(p[u_ax] - rx_c[r, u_ax]) - half)
            dv = p[1 - u_ax] - rx_c[r, 1 - u_ax]
            t_rx = np.hypot(np.hypot(du, dv), p[2] - rx_c[r, 2]) / C
            s = (t_tx + t_rx - t0_ev[e]) / dt
            i0 = int(np.floor(s))
            rf[e, r, i0] += 1.0 - (s - i0)
            rf[e, r, i0 + 1] += s - i0
    return rf


def _peak_mm(volume, axes):
    ix, iy, iz = np.unravel_index(np.argmax(np.abs(volume)), volume.shape)
    return axes["x_mm"][ix], axes["y_mm"][iy], axes["z_mm"][iz]


def test_long_flat_element_hears_from_its_nearest_point():
    """One 0.3 x 10 mm flat element, a point 3 mm off its centre along the bar, 15 mm
    deep (inside its near field, L²/λ = 160 mm). The echo comes from the element's
    nearest point, so DAS must place the point at 15 mm; measured from the element
    centre it would land 0.28 mm deeper."""
    from esdiva.transducers import LinearArrayTransducer
    from esdiva.utilities import tone_burst

    fc, fs = 5e6, 100e6
    bar = LinearArrayTransducer(
        n_elements=1, element_width_mm=0.3, element_height_mm=10, kerf_mm=0.0,
        no_sub_x=3, no_sub_y=100, frequency_Hz=fc,
    )  # fmt: skip
    bar.impulse_response = tone_burst(fc, 2, fs=fs)
    sim = Reception(bar, bar.copy(), c=C, fs=fs, excitation=tone_burst(fc, 1, fs=fs),
                    verbose=False)  # fmt: skip
    rf, coords = sim.pulse_echo_rf(np.array([[0.0, 3.0, 15.0]]), np.ones(1))
    z = np.arange(14.5, 15.8, 0.01)
    line = np.stack([np.zeros_like(z), np.full_like(z, 3.0), z], axis=-1)
    image, _ = DAS(RF2IQ(rf[None], coords, fc)[0], RF2IQ(rf[None], coords, fc)[1],
                   bar, bar, line, c=C, fnum=0.1)  # fmt: skip
    assert z[np.argmax(np.abs(image))] == pytest.approx(15.0, abs=0.03)


@pytest.mark.parametrize("columns_send", [True, False])
def test_point_localized_synthetic(columns_send):
    """Delta at the analytic delay must beamform to the true voxel, in both
    orientations (columns send along x, or rows send along y)."""
    rca = RowColumnAddressedTransducer(
        n_elements=17,
        element_width_mm=0.55,
        kerf_mm=0.05,
        no_sub_x=1,
        no_sub_y=4,
        frequency_Hz=3e6,
    )
    tx, rx = (rca.columns, rca.rows) if columns_send else (rca.rows, rca.columns)
    # Off-centre and shallow: treating the bars as points misses it by 0.3 mm.
    point = np.array([2.5, -2.0, 8.0])
    angles = [-6.0, 0.0, 6.0]
    dt = 1.0 / 50e6
    t0_ev = np.array([2e-6, 2.5e-6, 3e-6])  # Distinct per-event t0.
    events = _plane_wave_events(tx, angles)
    rf = _delta_rf(point, angles, tx, rx, rca.bar_length_mm, t0_ev, dt)
    grid = {
        "x_extent": [point[0] - 1.5, point[0] + 1.5],
        "y_extent": [point[1] - 1.5, point[1] + 1.5],
        "z_extent": [point[2] - 2.0, point[2] + 2.0],
        "dx": 0.1,
        "dy": 0.1,
        "dz": 0.05,
    }
    vol, axes = DAS(rf, {"t0_per_event": t0_ev, "dt": dt}, tx, rx, grid, events,
                    c=C, fnum=0.8)  # fmt: skip
    np.testing.assert_allclose(_peak_mm(vol, axes), point, atol=0.11)  # One voxel.


@pytest.mark.parametrize("iq", [False, True])
def test_point_localized_end_to_end(iq):
    """Full chain: Reception RCA sequence → (RF2IQ) → DAS → peak at the scatterer.

    This is the convention guard: it fails if the beamformer's time origin
    disagrees with the simulator's beam-axis-referenced ``t0``, if the
    plane-wave delay sign flips, or if the IQ carrier phase is not restored.
    """
    fc, fs = 3e6, 50e6
    n = 8
    # Columns transmit, the crossing rows receive.
    rca = RowColumnAddressedTransducer(
        n_elements=n,
        element_width_mm=0.55,
        kerf_mm=0.05,
        no_sub_x=1,
        no_sub_y=8,
        frequency_Hz=fc,
    )
    tx, rx = rca.columns, rca.rows

    t = np.arange(0, 2 / fc, 1 / fs)
    exc = (np.sin(2 * np.pi * fc * t) * np.hanning(t.size)).astype(np.float32)
    sim = Reception(tx, rx, c=C, fs=fs, excitation=exc, verbose=False)

    point = np.array([[0.8, -0.6, 12.0]], dtype=np.float32)
    angles = [-5.0, 0.0, 5.0]
    events = _plane_wave_events(tx, angles)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rf, coords = sim.sequence_rf(point, np.array([1.0], np.float32), events)
    if iq:
        rf, coords = RF2IQ(rf, coords, fc)

    grid = {
        "x_extent": [-1.2, 2.8],
        "y_extent": [-2.6, 1.4],
        "z_extent": [10.0, 14.0],
        "dx": 0.1,
        "dy": 0.1,
        "dz": 0.05,
    }
    vol, axes = DAS(rf, coords, tx, rx, grid, events, c=C, fnum=0.7)
    env = np.abs(vol) if iq else np.abs(hilbert(vol, axis=2))
    peak = _peak_mm(env, axes)
    # Half a wavelength (λ = 0.51 mm) of tolerance on each axis.
    np.testing.assert_allclose(peak, point[0], atol=0.3)


def test_focused_sheet_beyond_its_focus_line():
    """Columns focused at 8 mm make a sheet that converges on a LINE along the bars;
    a point beyond it, off-centre along the bars, must image at its true depth
    (a point virtual source put it 0.25 mm shallow, measured)."""
    from esdiva.utilities import tone_burst

    fc, fs = 3e6, 50e6
    rca = RowColumnAddressedTransducer(
        n_elements=16, element_width_mm=0.45, kerf_mm=0.05, no_sub_x=1, no_sub_y=32,
        frequency_Hz=fc,
    )  # fmt: skip
    tx, rx = rca.columns, rca.rows
    for probe in (tx, rx):
        probe.impulse_response = tone_burst(fc, 2, fs=fs)
    point = np.array([[0.8, -2.5, 14.0]])
    events = []
    for x_f in (0.0, 0.8, 1.6):
        tx.compute_delays(focus_mm=[x_f, 0, 8.0])
        events.append({"delays": tx.delays.copy(), "apodization": np.ones(16),
                       "virtual_source_mm": [x_f, 0, 8.0]})  # fmt: skip
    sim = Reception(tx, rx, c=C, fs=fs, excitation=tone_burst(fc, 1, fs=fs),
                    verbose=False)  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rf, coords = sim.sequence_rf(point, np.ones(1), events)
    iq, coords_iq = RF2IQ(rf, coords, fc)
    grid = {"x_extent": [-0.7, 2.3], "y_extent": [-4, -1], "z_extent": [12.5, 15.5],
            "dx": 0.05, "dy": 0.1, "dz": 0.025}  # fmt: skip
    vol, axes = DAS(iq, coords_iq, tx, rx, grid, events, c=C, fnum=0.8)
    np.testing.assert_allclose(_peak_mm(vol, axes), point[0], atol=0.12)
