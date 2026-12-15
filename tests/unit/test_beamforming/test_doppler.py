"""Doppler chain: SVD clutter filter, echo centre frequency, Kasai velocity."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from esdiva.beamforming import echo_center_frequency, kasai_velocity, svd_clutter_filter

C, F, PRF, K = 1540.0, 4e6, 5e3, 16


def _packet(v_z, n_pix=50, seed=0):
    """IQ packet of moving speckle: each pixel turns by -4π·f·v_z·T/c per image."""
    rng = np.random.default_rng(seed)
    amp = rng.normal(size=n_pix) + 1j * rng.normal(size=n_pix)
    k = np.arange(K)[:, None]
    return amp * np.exp(-1j * 4 * np.pi * F * v_z * k / (PRF * C))


@pytest.mark.parametrize("v_z", [-0.2, 0.0, 0.15])
def test_kasai_recovers_velocity_and_sign(v_z):
    assert_allclose(kasai_velocity(_packet(v_z), PRF, F, c=C), v_z, atol=1e-9)


def test_kasai_aliases_beyond_vmax():
    v_max = C * PRF / (4 * F)
    v = kasai_velocity(_packet(1.2 * v_max), PRF, F, c=C)
    assert_allclose(v, 1.2 * v_max - 2 * v_max, atol=1e-9)


def test_svd_removes_bright_still_tissue():
    blood = _packet(0.2, seed=1)
    tissue = 100 * np.ones((K, 1)) * np.exp(1j * np.arange(50))
    filtered = svd_clutter_filter(blood + tissue, n_tissue=1)
    assert np.abs(filtered.mean(axis=0)).max() < 0.1 * np.abs(blood).mean()
    assert_allclose(kasai_velocity(filtered, PRF, F, c=C), 0.2, atol=0.01)
    assert_allclose(svd_clutter_filter(blood, 0), blood)
    with pytest.raises(ValueError, match="n_tissue"):
        svd_clutter_filter(blood, K)


def test_echo_center_frequency_analytic_and_baseband():
    fs, f = 40e6, 3.7e6
    t = np.arange(400) / fs
    analytic = np.exp(-(((t - 5e-6) / 1e-6) ** 2)) * np.exp(2j * np.pi * f * t)
    assert_allclose(echo_center_frequency(analytic, fs), f, rtol=1e-6)
    baseband = analytic * np.exp(-2j * np.pi * 5e6 * t)
    assert_allclose(echo_center_frequency(baseband, fs, fc=5e6), f, rtol=1e-6)
