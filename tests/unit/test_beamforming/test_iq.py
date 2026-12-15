import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.signal import hilbert

from esdiva.beamforming import IQ2RF, RF2IQ

FS, FC, T0 = 100e6, 5e6, 13e-6


@pytest.fixture
def rf():
    t = T0 + np.arange(1000) / FS
    tc = T0 + 5e-6
    burst = np.exp(-(((t - tc) / 0.3e-6) ** 2)) * np.cos(2 * np.pi * FC * (t - tc))
    return np.stack([burst, 0.5 * np.roll(burst, 40)])


def test_envelope_matches_hilbert(rf):
    iq = RF2IQ(rf, FS, FC, t0=T0)
    ref = np.abs(hilbert(rf, axis=-1))
    assert_allclose(np.abs(iq), ref, atol=0.01 * ref.max())


def test_round_trip(rf):
    back = IQ2RF(RF2IQ(rf, FS, FC, t0=T0), FS, FC, t0=T0)
    assert_allclose(back, rf, atol=0.01 * np.abs(rf).max())


def test_decimation(rf):
    full = RF2IQ(rf, FS, FC, t0=T0)
    dec = RF2IQ(rf, FS, FC, t0=T0, decimation=4)
    assert dec.shape == (2, 250)
    assert_allclose(dec, full[:, ::4])


def test_axis(rf):
    assert_allclose(RF2IQ(rf.T, FS, FC, t0=T0, axis=0).T, RF2IQ(rf, FS, FC, t0=T0))


@pytest.mark.parametrize("fc", [FS / 2, 0.0])
def test_invalid_fc(rf, fc):
    with pytest.raises(ValueError, match="fc"):
        RF2IQ(rf, FS, fc)


def test_invalid_decimation(rf):
    with pytest.raises(ValueError, match="decimation"):
        RF2IQ(rf, FS, FC, decimation=0)


def test_warns_when_mixing_copy_folds_into_band(rf):
    with pytest.warns(UserWarning, match="folds into the low-pass band"):
        RF2IQ(rf, fs=12e6, fc=5e6)


def test_short_record_matches_hilbert_envelope():
    """A record shorter than the filter's default padding (3 x 101 samples) still
    demodulates, with the Hilbert envelope away from the edges."""
    t = T0 + np.arange(200) / FS
    tc = T0 + 1e-6
    rf = np.exp(-(((t - tc) / 0.3e-6) ** 2)) * np.cos(2 * np.pi * FC * (t - tc))
    env = np.abs(RF2IQ(rf, FS, FC, t0=T0))
    ref = np.abs(hilbert(rf))
    assert_allclose(env[30:-30], ref[30:-30], atol=0.02 * ref.max())
