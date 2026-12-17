"""Tests for the delay-and-sum beamformer `DAS`.

Reference: for each transmit the textbook arrival time at a point p is written out
explicitly (plane, diverging, focused, single element), a one-point echo is
synthesized on every channel at ``t_tx(p) + |p − r_e|/c``, and the beamformed image
must peak at p. `DAS` gets only the delays (plus the focus beyond a focus), so this
checks the earliest-wavelet transmit time and the virtual-source model. The IQ path must
equal DAS of the analytic signal (the carrier phase restored at each read time).
"""

import numpy as np
import pytest
from scipy.signal import hilbert

from esdiva.beamforming import DAS, RF2IQ

C = 1540.0
FS = 40e6
FC = 4e6
POINT_MM = np.array([1.0, 0.0, 20.0])
GRID = {
    "x_extent": [-2.0, 4.0],
    "y_extent": [-0.6, 0.61],
    "z_extent": [17.0, 23.0],
    "dx": 0.2,
    "dy": 0.3,
    "dz": 0.1,
}


class _Array:
    """Minimal stand-in for a transducer: an 8x8 matrix, 0.5 mm pitch."""

    def __init__(self):
        u = (np.arange(8) - 3.5) * 0.5e-3
        xx, yy = np.meshgrid(u, u, indexing="ij")
        self.element_centers = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(64)])


def _pulse():
    """2-cycle Hann-windowed burst at FC whose centre sample is the carrier maximum."""
    t = np.arange(0, 2 / FC, 1.0 / FS)
    return (np.cos(2 * np.pi * FC * (t - t[-1] / 2)) * np.hanning(t.size)).astype(
        np.float32
    )


def _synth_rf(el_m, t_tx_point, point_mm):
    """One event's RF: the echo of a unit point at `point_mm` on every channel.

    The causal pulse starts at ``t_tx_point + |p − r_r|/c``; ``coords["t0"] = -lag``
    makes it peak at the geometric round-trip time, as the reception simulators do.
    """
    t_back = np.linalg.norm(el_m - point_mm * 1e-3, axis=1) / C
    pulse = _pulse()
    lag = (pulse.size - 1) / 2.0 / FS
    t = np.arange(1600) / FS
    rf = np.zeros((el_m.shape[0], t.size), dtype=np.float32)
    for r in range(el_m.shape[0]):
        rf[r] = np.interp(
            t - (t_tx_point + t_back[r]),
            np.arange(pulse.size) / FS,
            pulse,
            left=0.0,
            right=0.0,
        )
    return rf[None], {"t0": -lag, "dt": 1.0 / FS}


def _peak_mm(envelope, axes):
    i = np.unravel_index(np.argmax(envelope), envelope.shape)
    return np.array([axes["x_mm"][i[0]], axes["y_mm"][i[1]], axes["z_mm"][i[2]]])


def _event(basis, el):
    """Delays of one transmit and the arrival time of its wave at the point."""
    p = POINT_MM * 1e-3
    apod = np.ones(64)
    if basis == "plane_wave":
        n = np.array([np.sin(np.deg2rad(8.0)), 0.0, np.cos(np.deg2rad(8.0))])
        xi = el @ n
        delays = (xi - xi.min()) / C
        t_tx = (p @ n - xi.max()) / C  # Bulk delay removed from the time axis.
    elif basis == "diverging_wave":
        vs = np.array([2.0, 0.0, -10.0]) * 1e-3
        d = np.linalg.norm(el - vs, axis=1)
        delays = (d - d.min()) / C
        t_tx = (np.linalg.norm(p - vs) - d.max()) / C
    elif basis in ("focused_beyond", "focused_before"):
        # Focus 6 mm above the point (the wave diverges again: needs the virtual
        # source) or below it (still converging: the delays alone are enough).
        z_f = 14.0 if basis == "focused_beyond" else 22.0
        vs = np.array([1.0, 0.0, z_f]) * 1e-3
        d = np.linalg.norm(el - vs, axis=1)
        delays = (d.max() - d) / C
        t_tx = (d.min() + np.sign(p[2] - vs[2]) * np.linalg.norm(p - vs)) / C
        if basis == "focused_beyond":
            return {
                "delays": delays,
                "apodization": apod,
                "virtual_source_mm": vs * 1e3,
            }, t_tx
    else:  # Synthetic aperture: one corner element fires.
        apod = np.zeros(64)
        apod[0] = 1.0
        delays = np.zeros(64)
        t_tx = np.linalg.norm(p - el[0]) / C
    return {"delays": delays, "apodization": apod}, t_tx


BASES = ["plane_wave", "diverging_wave", "focused_beyond", "focused_before", "single"]


@pytest.mark.parametrize("basis", BASES)
def test_rf_point_reconstructs_at_true_position(basis):
    arr = _Array()
    event, t_tx = _event(basis, arr.element_centers)
    rf, coords = _synth_rf(arr.element_centers, t_tx, POINT_MM)
    image, axes = DAS(
        rf, coords, arr, arr, GRID, [event], c=C, fnum=0.5, rx_apodization="rect"
    )
    err = np.abs(_peak_mm(np.abs(hilbert(image, axis=2)), axes) - POINT_MM)
    assert np.all(err <= np.array([GRID["dx"], GRID["dy"], GRID["dz"]]) + 1e-9), err


@pytest.mark.parametrize("basis", BASES)
def test_iq_equals_das_of_analytic_signal(basis):
    """IQ in -> complex image = DAS of the analytic RF (carrier phase restored)."""
    arr = _Array()
    event, t_tx = _event(basis, arr.element_centers)
    rf, coords = _synth_rf(arr.element_centers, t_tx, POINT_MM)
    iq, coords_iq = RF2IQ(rf, coords, FC)
    image_iq, axes = DAS(iq, coords_iq, arr, arr, GRID, [event], c=C, fnum=0.5)
    # Reference: the analytic RF (iq times its carrier, = hilbert(rf)) on an 8x finer
    # time grid, so that interpolating the fast carrier adds no error of its own.
    t = coords["t0"] + np.arange(rf.shape[-1]) / FS
    t_fine = coords["t0"] + np.arange(8 * rf.shape[-1] - 7) / (8 * FS)
    iq_fine = np.stack(
        [
            [
                np.interp(t_fine, t, ch.real) + 1j * np.interp(t_fine, t, ch.imag)
                for ch in ev
            ]
            for ev in iq
        ]
    )
    analytic = iq_fine * np.exp(2j * np.pi * FC * t_fine)
    fine = {"t0": coords["t0"], "dt": 1 / (8 * FS)}
    kw = {"c": C, "fnum": 0.5}
    re, _ = DAS(analytic.real, fine, arr, arr, GRID, [event], **kw)
    im, _ = DAS(analytic.imag, fine, arr, arr, GRID, [event], **kw)
    ref = re + 1j * im
    np.testing.assert_allclose(image_iq, ref, atol=0.01 * np.abs(ref).max())
    err = np.abs(_peak_mm(np.abs(image_iq), axes) - POINT_MM)
    assert np.all(err <= np.array([GRID["dx"], GRID["dy"], GRID["dz"]]) + 1e-9), err


def test_decimated_iq_keeps_the_image():
    """IQ is slow: 2x decimated IQ (20 MHz, 5x the pulse bandwidth) keeps the image.

    DAS interpolates linearly between IQ samples; measured on this pulse, the loss is
    1.5 % at 5x the bandwidth, 3.5 % at 3.3x and 8 % at 2.5x.
    """
    arr = _Array()
    event, t_tx = _event("plane_wave", arr.element_centers)
    rf, coords = _synth_rf(arr.element_centers, t_tx, POINT_MM)
    full, _ = DAS(*RF2IQ(rf, coords, FC), arr, arr, GRID, [event], c=C)
    dec, _ = DAS(*RF2IQ(rf, coords, FC, decimation=2), arr, arr, GRID, [event], c=C)
    np.testing.assert_allclose(
        np.abs(dec), np.abs(full), atol=0.02 * np.abs(full).max()
    )


def test_frames_and_points():
    """A frame axis gives one image per frame; an array of points equals the grid."""
    arr = _Array()
    event, t_tx = _event("diverging_wave", arr.element_centers)
    rf, coords = _synth_rf(arr.element_centers, t_tx, POINT_MM)
    image, axes = DAS(rf, coords, arr, arr, GRID, [event], c=C)
    frames, _ = DAS(np.stack([rf, 2 * rf]), coords, arr, arr, GRID, [event], c=C)
    np.testing.assert_allclose(frames[0], image)
    np.testing.assert_allclose(frames[1], 2 * image, rtol=1e-5, atol=1e-6)
    shifted = dict(coords, t0_per_event=[coords["t0"], coords["t0"] + 1 / FS])
    per_shot, _ = DAS(np.stack([rf, rf]), shifted, arr, arr, GRID, [event], c=C)
    one_late, _ = DAS(
        rf, dict(coords, t0=coords["t0"] + 1 / FS), arr, arr, GRID, [event], c=C
    )
    np.testing.assert_allclose(per_shot[1], one_late)  # Each shot keeps its own t0.
    grid = np.stack(
        np.meshgrid(axes["x_mm"], axes["y_mm"], axes["z_mm"], indexing="ij"), -1
    )
    points, _ = DAS(rf, coords, arr, arr, grid[:, 2, :], [event], c=C)
    np.testing.assert_allclose(points, image[:, 2, :], rtol=1e-5, atol=1e-6)


def test_inverted_polarity_element_still_fires():
    """A negative apodization inverts the pulse; the element keeps its timing."""
    arr = _Array()
    el = arr.element_centers
    rf, coords = _synth_rf(el, np.linalg.norm(POINT_MM * 1e-3 - el[0]) / C, POINT_MM)
    images = []
    for weight in (1.0, -1.0):
        apod = np.zeros(64)
        apod[0] = weight
        images.append(DAS(rf, coords, arr, arr, GRID, [{"apodization": apod}], c=C)[0])
    np.testing.assert_allclose(images[1], images[0])


def test_invalid_inputs():
    arr = _Array()
    rf = np.zeros((1, 64, 100), dtype=np.float32)
    coords = {"t0": 0.0, "dt": 1.0 / FS}
    with pytest.raises(ValueError, match="f_demod"):
        DAS(rf.astype(np.complex64), coords, arr, arr, GRID, [{}])
    with pytest.raises(ValueError, match="silences"):
        DAS(rf, coords, arr, arr, GRID, [{"apodization": np.zeros(64)}])
    with pytest.raises(ValueError, match="events"):
        DAS(rf, coords, arr, arr, GRID, [{}, {}])


def test_convex_array_wide_angle_point():
    """On a convex array each element judges the F-number from its own normal (as
    MUST does): a point 20° off axis, imaged on a polar grid, peaks where it is. A
    gate built for a flat array (|x − x_e| <= z/(2·F#)) puts it 3 mm away (measured)."""
    from esdiva.reception import Reception
    from esdiva.transducers import ConvexArrayTransducer
    from esdiva.utilities import tone_burst

    r_mm = 30.0
    probe = ConvexArrayTransducer(
        n_elements=64, element_width_mm=0.4, element_height_mm=6, kerf_mm=0.05,
        radius_of_curvature_mm=r_mm, no_sub_x=1, no_sub_y=2, frequency_Hz=FC,
    )  # fmt: skip
    probe.impulse_response = tone_burst(FC, n_cycles=2, fs=FS)
    sim = Reception(probe, probe.copy(), c=C, fs=FS,
                    excitation=tone_burst(FC, n_cycles=1, fs=FS), verbose=False)  # fmt: skip
    # Diverging wave from the centre of curvature: the whole sector is lit.
    event = {"delays": probe.compute_delays(focus_mm=[0, 0, -r_mm], inplace=False)}
    angle, depth = (
        np.deg2rad(20.0),
        35.0,
    )  # Range from the centre element along the ray.
    point = np.array(
        [(r_mm + depth) * np.sin(angle), 0, (r_mm + depth) * np.cos(angle) - r_mm]
    )
    rf, coords = sim.sequence_rf(point[None], np.ones(1), [event])
    theta = angle + np.deg2rad(np.linspace(-3, 3, 61))
    rng = depth + np.linspace(-1.5, 1.5, 61)
    th, rr = np.meshgrid(theta, rng, indexing="ij")
    polar = np.stack(
        [(r_mm + rr) * np.sin(th), 0 * th, (r_mm + rr) * np.cos(th) - r_mm], -1
    )
    image, axes = DAS(
        *RF2IQ(rf, coords, FC), probe, probe, polar, [event], c=C, fnum=1.5
    )
    i = np.unravel_index(np.argmax(np.abs(image)), image.shape)
    peak = np.array([axes["x_mm"][i], 0.0, axes["z_mm"][i]])
    assert np.linalg.norm(peak - point) < 0.1, (peak, point)


def test_separate_transmit_and_receive_arrays():
    """TX and RX are separate objects, as in `Reception(tx, rx)`: half the matrix
    fires a steered plane wave, the whole matrix listens. With `events=None` the
    transmit is read from `tx.delays` / `tx.apodization`."""
    rx = _Array()
    tx = _Array()
    tx.element_centers = rx.element_centers[:32]  # The first four rows fire.
    n = np.array([np.sin(np.deg2rad(5.0)), 0.0, np.cos(np.deg2rad(5.0))])
    xi = tx.element_centers @ n
    tx.delays, tx.apodization = (xi - xi.min()) / C, np.ones(32)
    t_tx = (POINT_MM * 1e-3 @ n - xi.max()) / C
    rf, coords = _synth_rf(rx.element_centers, t_tx, POINT_MM)  # 64 receive channels.
    image, axes = DAS(rf, coords, tx, rx, GRID, c=C, fnum=0.5, rx_apodization="rect")
    err = np.abs(_peak_mm(np.abs(hilbert(image, axis=2)), axes) - POINT_MM)
    assert np.all(err <= np.array([GRID["dx"], GRID["dy"], GRID["dz"]]) + 1e-9), err
    with pytest.raises(ValueError, match="channels"):
        DAS(rf[:, :32], coords, tx, rx, GRID)


def test_moved_probe_images_like_at_rest():
    """Tilted and shifted below z = 0, a probe focusing beyond a point gives the same
    image as at rest: "before / beyond the focus" and the receive aperture are read
    along the probe's own axis, not world z."""
    a = np.deg2rad(20.0)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    t_mm = np.array([0.0, 0.0, -30.0])

    rest = _Array()
    rest.element_normals = np.tile([0.0, 0.0, 1.0], (64, 1))
    moved = _Array()
    moved.element_centers = rest.element_centers @ R.T + t_mm * 1e-3
    moved.element_normals = rest.element_normals @ R.T
    moved.beam_axis = R[:, 2]

    event, t_tx = _event("focused_beyond", rest.element_centers)
    rf, coords = _synth_rf(rest.element_centers, t_tx, POINT_MM)  # Same echoes.
    event_moved = dict(event, virtual_source_mm=R @ event["virtual_source_mm"] + t_mm)
    assert event_moved["virtual_source_mm"][2] < 0
    x, z = np.meshgrid(np.arange(-1, 3, 0.2), np.arange(18, 22, 0.1), indexing="ij")
    pixels = np.stack([x, np.zeros_like(x), z], axis=-1)
    image, _ = DAS(rf, coords, rest, rest, pixels, [event], c=C)
    image_moved, _ = DAS(
        rf, coords, moved, moved, pixels @ R.T + t_mm, [event_moved], c=C
    )
    np.testing.assert_allclose(image_moved, image, atol=1e-3 * np.abs(image).max())


def test_event_with_wrong_number_of_delays():
    arr = _Array()
    rf = np.zeros((1, 64, 100), dtype=np.float32)
    with pytest.raises(ValueError, match="one value per tx element"):
        DAS(rf, {"t0": 0.0, "dt": 1 / FS}, arr, arr, GRID, [{"delays": np.zeros(32)}])


def test_virtual_source_event_of_a_lensed_element():
    """A diverging lens cap fired alone: giving DAS its phase centre as the event's
    virtual source must image the point where the element model alone does (the lens
    delay enters the fitted source time with its sign)."""
    from esdiva.reception import Reception
    from esdiva.transducers import RadialProfileTransducer

    cap = RadialProfileTransducer(
        diameter_mm=3.82,
        surface_sag_mm=lambda r: np.sqrt(3.2**2 - np.asarray(r) ** 2) - 3.2,
        no_sub_diameter=30, frequency_Hz=1e6,
    )  # fmt: skip
    burst = (np.sin(2e6 * np.pi * np.arange(0, 2e-6, 2e-8)) * np.hanning(100)).astype(
        np.float32
    )
    cap.impulse_response = burst
    rx = cap.copy()
    sim = Reception(cap, rx, fs=50e6, c=C, excitation=burst, verbose=False)
    rf, coords = sim.sequence_rf(np.array([[0.0, 0.0, 20.0]]), [1.0], [{}])
    iq, coords_iq = RF2IQ(rf, coords, 1e6)
    line = np.stack([np.zeros(301), np.zeros(301), np.linspace(18, 22, 301)], -1)
    source = {"virtual_source_mm": cap.element_lens_centers[0] * 1e3}
    plain = np.abs(DAS(iq, coords_iq, cap, rx, line, [{}], c=C)[0])
    sourced = np.abs(DAS(iq, coords_iq, cap, rx, line, [source], c=C)[0])
    assert abs(line[np.argmax(plain), 2] - 20.0) < 0.15
    assert abs(line[np.argmax(sourced), 2] - line[np.argmax(plain), 2]) < 0.03
