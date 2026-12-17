import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.signal import hilbert

from esdiva.beamforming import IQ2RF, RF2IQ

FS, FC, T0 = 100e6, 5e6, 13e-6
COORDS = {"t0": T0, "dt": 1 / FS}


@pytest.fixture
def rf():
    t = T0 + np.arange(1000) / FS
    tc = T0 + 5e-6
    burst = np.exp(-(((t - tc) / 0.3e-6) ** 2)) * np.cos(2 * np.pi * FC * (t - tc))
    return np.stack([burst, 0.5 * np.roll(burst, 40)])


def test_matches_hilbert_times_carrier(rf):
    """IQ = analytic signal · e^(-j 2π fc t), on the absolute time t."""
    iq, coords_iq = RF2IQ(rf, COORDS, FC)
    t = T0 + np.arange(rf.shape[-1]) / FS
    ref = hilbert(rf, axis=-1) * np.exp(-2j * np.pi * FC * t)
    assert_allclose(iq, ref, atol=0.01 * np.abs(ref).max())
    assert coords_iq["f_demod"] == FC and coords_iq["t0"] == T0


def test_round_trip(rf):
    back, coords_rf = IQ2RF(*RF2IQ(rf, COORDS, FC))
    assert_allclose(back, rf, atol=0.01 * np.abs(rf).max())
    assert "f_demod" not in coords_rf


def test_decimation(rf):
    full, _ = RF2IQ(rf, COORDS, FC)
    dec, coords_dec = RF2IQ(rf, COORDS, FC, decimation=4)
    assert dec.shape == (2, 250)
    assert_allclose(dec, full[:, ::4])
    assert coords_dec["dt"] == pytest.approx(4 / FS)


def test_each_event_mixed_on_its_own_t0(rf):
    """With t0_per_event, event k is demodulated against its own clock."""
    events = np.stack([rf, rf])  # (2 events, 2 channels, time)
    t0s = [T0, T0 + 37e-9]
    iq, _ = RF2IQ(events, {"t0_per_event": t0s, "dt": 1 / FS}, FC)
    for k, t0 in enumerate(t0s):
        assert_allclose(iq[k], RF2IQ(rf, {"t0": t0, "dt": 1 / FS}, FC)[0])


def test_packet_with_one_t0_per_event_of_every_frame(rf):
    """A (frames, events, ...) packet may carry one t0 per event of every frame,
    frame after frame, as DAS reads it."""
    packet = np.stack([np.stack([rf, rf])] * 3)  # (3 frames, 2 events, 2 ch, time)
    t0s = T0 + np.arange(6) * 37e-9
    iq, _ = RF2IQ(packet, {"t0_per_event": t0s, "dt": 1 / FS}, FC)
    for k, t0 in enumerate(t0s):
        ref = RF2IQ(rf, {"t0": t0, "dt": 1 / FS}, FC)[0]
        assert_allclose(iq[k // 2, k % 2], ref)


@pytest.mark.parametrize("fc", [FS / 2, 0.0])
def test_invalid_fc(rf, fc):
    with pytest.raises(ValueError, match="f_demod"):
        RF2IQ(rf, COORDS, fc)


def test_invalid_decimation(rf):
    with pytest.raises(ValueError, match="decimation"):
        RF2IQ(rf, COORDS, FC, decimation=0)


def test_warns_when_mixing_copy_folds_into_band(rf):
    with pytest.warns(UserWarning, match="folds into the low-pass band"):
        RF2IQ(rf, {"t0": 0.0, "dt": 1 / 12e6}, 5e6)


def test_short_record_matches_hilbert_envelope():
    """A record shorter than the filter's default padding still demodulates."""
    t = T0 + np.arange(200) / FS
    tc = T0 + 1e-6
    rf = np.exp(-(((t - tc) / 0.3e-6) ** 2)) * np.cos(2 * np.pi * FC * (t - tc))
    env = np.abs(RF2IQ(rf, COORDS, FC)[0])
    ref = np.abs(hilbert(rf))
    assert_allclose(env[30:-30], ref[30:-30], atol=0.02 * ref.max())
