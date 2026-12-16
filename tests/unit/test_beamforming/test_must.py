"""Tests for `must_param`: eSDIva data described in MUST's conventions.

Reference 1: MUST's own element layout (`param.getElementPositions`, written out here
from its source) must land on eSDIva's element centres once `z_shift` is applied.
Reference 2 (when PyMUST is installed): `pymust.dasmtx` on eSDIva IQ must give the
same image as `DAS`.
"""

import numpy as np
import pytest

from esdiva.beamforming import DAS, RF2IQ, must_param
from esdiva.reception import Reception
from esdiva.transducers import ConvexArrayTransducer, LinearArrayTransducer
from esdiva.utilities import tone_burst

C, FS, FC = 1540.0, 40e6, 3.5e6
COORDS = {"t0": 1e-6, "dt": 1 / FS}


def _linear():
    return LinearArrayTransducer(
        n_elements=32, element_width_mm=0.35, element_height_mm=5, kerf_mm=0.05,
        no_sub_x=1, no_sub_y=2, frequency_Hz=FC,
    )  # fmt: skip


def _convex():
    return ConvexArrayTransducer(
        n_elements=48, element_width_mm=0.4, element_height_mm=6, kerf_mm=0.05,
        radius_of_curvature_mm=30, no_sub_x=1, no_sub_y=2, frequency_Hz=FC,
    )  # fmt: skip


def _must_positions(f):
    """MUST's element layout (PyMUST `Param.getElementPositions`)."""
    n, pitch, radius = f["Nelements"], f["pitch"], f["radius"]
    if np.isinf(radius):
        return (np.arange(n) - (n - 1) / 2) * pitch, np.zeros(n)
    chord = 2 * radius * np.sin(np.arcsin(pitch / 2 / radius) * (n - 1))
    h = np.sqrt(radius**2 - chord**2 / 4)
    th = np.linspace(np.arctan2(-chord / 2, h), np.arctan2(chord / 2, h), n)
    return radius * np.sin(th), radius * np.cos(th) - h


@pytest.mark.parametrize("make", [_linear, _convex])
def test_element_layout_matches_must(make):
    probe = make()
    delays = np.linspace(0, 1e-6, probe.n_elements)
    f, z_shift = must_param(probe, COORDS, {"delays": delays})
    xe, ze = _must_positions(f)
    np.testing.assert_allclose(xe, probe.element_centers[:, 0], atol=1e-9)
    np.testing.assert_allclose(ze, probe.element_centers[:, 2] + z_shift, atol=1e-9)
    np.testing.assert_allclose(f["TXdelay"].ravel(), delays - delays.max())
    assert f["fs"] == pytest.approx(FS) and f["t0"] == COORDS["t0"]


def test_rejects_other_probes():
    with pytest.raises(ValueError, match="linear and convex"):
        must_param(object(), COORDS, {})


@pytest.mark.parametrize("make", [_linear, _convex])
def test_pymust_dasmtx_equals_das(make):
    pymust = pytest.importorskip("pymust")
    probe = make()
    probe.impulse_response = tone_burst(FC, n_cycles=2, fs=FS)
    sim = Reception(probe, probe.copy(), c=C, fs=FS,
                    excitation=tone_burst(FC, n_cycles=1, fs=FS), verbose=False)  # fmt: skip
    delays = probe.compute_delays(focus_mm=[0, 0, -20], inplace=False)  # Diverging.
    event = {"delays": delays, "apodization": np.ones(probe.n_elements)}
    rf, coords = sim.sequence_rf(np.array([[2.0, 0.0, 25.0]]), np.ones(1), [event])
    iq, coords_iq = RF2IQ(rf, coords, FC)
    x, z = np.meshgrid(np.linspace(0, 4, 21), np.linspace(23, 27, 81), indexing="ij")
    pixels = np.stack([x, np.zeros_like(x), z], axis=-1)
    ours, _ = DAS(iq, coords_iq, probe, probe, pixels, [event], c=C, fnum=1.5,
                  rx_apodization="rect")  # fmt: skip
    fields, z_shift = must_param(probe, coords_iq, event, c=C)
    param = pymust.utils.Param()
    param.update(dict(fields, fnumber=1.5))
    sig = iq[0].T  # MUST: time along rows, one column per element.
    m = pymust.dasmtx(sig, x * 1e-3, z * 1e-3 + z_shift, fields["TXdelay"], param)
    theirs = pymust.utils.applyDasMTX(m, sig, x.shape)
    np.testing.assert_allclose(
        np.abs(ours), np.abs(theirs), atol=0.02 * np.abs(theirs).max()
    )


def test_rejects_rotated_array():
    from esdiva.transducers import RowColumnAddressedTransducer

    rca = RowColumnAddressedTransducer(
        n_elements=8, element_width_mm=0.3, kerf_mm=0.05, no_sub_x=1, no_sub_y=4,
        frequency_Hz=FC,
    )  # fmt: skip
    probe = rca.rows  # Elements along y: not MUST's frame.
    with pytest.raises(ValueError, match="linear and convex"):
        must_param(probe, COORDS, {})
