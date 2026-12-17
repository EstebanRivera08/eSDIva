"""Doppler from a packet of beamformed IQ images: clutter filter, centre frequency, Kasai.

A Doppler packet is K beamformed IQ images of the same region, one per shot, 1/PRF
apart (slow time). The clutter filter removes the tissue from those images, leaving
the signal of the moving scatterers (blood); Kasai turns the filtered packet into a
colour-Doppler velocity map, and its mean power over the packet is the power-Doppler map.
"""

import numpy as np
import numpy.typing as npt


def svd_clutter_filter(
    iq: npt.NDArray[np.complexfloating], n_tissue: int, *, axis: int = 0
) -> npt.NDArray[np.complexfloating]:
    """Remove the tissue from the beamformed IQ images of a Doppler packet (SVD filter).

    The packet is K beamformed IQ images of the same region, one per shot. What is
    left after the filter is the signal of the moving scatterers (blood), from which
    colour Doppler ([kasai_velocity][esdiva.beamforming.kasai_velocity]) and power
    Doppler (mean of |IQ|² over the packet) are computed.

    Tissue is tens of dB brighter than blood and almost still, so along slow time
    (image after image) it changes little and in the same way over large regions.
    Arrange the packet as a matrix, one column per pixel and one row per image: the
    tissue then collects in the few largest singular components, and blood in the
    weaker ones. Setting the `n_tissue` largest singular values to zero and rebuilding
    the packet keeps the blood (Demené et al., IEEE Trans. Med. Imaging 34(11),
    2271-2285, 2015). Unlike a fixed high-pass along slow time, it also removes slowly
    moving tissue.

    Parameters
    ----------
    iq : numpy.ndarray
        Doppler packet: K complex beamformed IQ images (any image shape), stacked
        along `axis` in shot order.
    n_tissue : int
        Number of largest singular components removed, `0 <= n_tissue < K` with K
        the number of images. 0 returns the packet unchanged.
    axis : int, default: 0
        Slow-time axis of `iq`.

    Returns
    -------
    numpy.ndarray
        The K images with the tissue removed (moving scatterers only), same shape as
        `iq`.

    Raises
    ------
    ValueError
        If `n_tissue` is not in `[0, K)`.
    """
    packet = np.moveaxis(np.asarray(iq), axis, 0)
    k = packet.shape[0]
    if not 0 <= n_tissue < k:
        raise ValueError(f"n_tissue must be in [0, {k}), got {n_tissue}.")
    casorati = packet.reshape(k, -1)  # One row per image, one column per pixel.
    u, s, vh = np.linalg.svd(casorati, full_matrices=False)
    s[:n_tissue] = 0.0
    filtered = ((u * s) @ vh).reshape(packet.shape)
    return np.moveaxis(filtered, 0, axis)


def echo_center_frequency(
    iq: npt.NDArray[np.complexfloating],
    fs: float,
    *,
    fc: float = 0.0,
    axis: int = -1,
) -> float:
    """Mean frequency of an echo, from the phase step between neighbouring samples.

    A Doppler velocity scales as 1/f, and the frequency the echo really has after
    pulse-echo filtering and delay-and-sum is lower than the probe's nominal
    frequency: measure it on the signal the estimator uses. Between two samples
    along fast time (or depth) the phase of a complex signal turns by 2π·f/fs on
    average; summing the lag-one products z_n* · z_(n+1) over all samples weights each
    by its power and gives that mean turn:

        f = fc + angle(Σ z_n* · z_(n+1)) · fs / (2π)

    Parameters
    ----------
    iq : numpy.ndarray
        Complex signal: baseband IQ channel data (from
        [RF2IQ][esdiva.beamforming.RF2IQ], then `fc` is its demodulation frequency),
        or a signal that still carries its carrier, `fc` = 0: an analytic signal, or
        a beamformed IQ image from [DAS][esdiva.beamforming.DAS], which puts the
        carrier phase back. Any shape; all other axes are averaged over.
    fs : float
        Sampling frequency along `axis` (Hz). For an image sampled in depth with a
        step dz, one sample is a round trip 2·dz/c, so `fs = c / (2·dz)`; it must
        stay above twice the echo frequency (with `fc` = 0) for the phase step not to
        wrap.
    fc : float, default: 0.0
        Demodulation frequency already removed from `iq` (Hz).
    axis : int, default: -1
        Fast-time (depth) axis.

    Returns
    -------
    float
        Mean echo frequency (Hz).
    """
    z = np.moveaxis(np.asarray(iq), axis, -1)
    r1 = np.sum(np.conj(z[..., :-1]) * z[..., 1:])
    return float(fc + np.angle(r1) * fs / (2 * np.pi))


def kasai_velocity(
    iq: npt.NDArray[np.complexfloating],
    prf: float,
    f_echo: float,
    *,
    c: float = 1540.0,
    axis: int = 0,
) -> npt.NDArray[np.floating]:
    """Colour Doppler: axial velocity per pixel from the phase turn between images (Kasai et al., 1985).

    Between two images, T = 1/`prf` apart, a scatterer moving along the beam by
    v_z·T changes its round trip by 2·v_z·T, so its IQ phase turns by
    -4π·f·v_z·T/c. The lag-one autocorrelation R1 = Σ IQ_k* · IQ_(k+1) averages that
    turn over the packet, weighting each pair by its power, and

        v_z = -c · prf / (4π · f_echo) · angle(R1)

    Positive v_z is along +z: deeper, away from the probe. Only the axial part of the
    motion is measured, and beyond `v_max = c · prf / (4 · f_echo)` the phase turn
    exceeds half a circle and the velocity aliases to the wrong sign.

    Parameters
    ----------
    iq : numpy.ndarray
        Doppler packet: K complex beamformed IQ images stacked along `axis`, with
        the tissue removed for blood (`svd_clutter_filter`).
    prf : float
        Image rate of the packet (Hz).
    f_echo : float
        Centre frequency of the beamformed echo (Hz), e.g. from
        [echo_center_frequency][esdiva.beamforming.echo_center_frequency].
    c : float, default: 1540.0
        Speed of sound (m/s).
    axis : int, default: 0
        Slow-time axis of `iq`.

    Returns
    -------
    numpy.ndarray
        Axial velocity v_z (m/s), shape of `iq` without `axis`.
    """
    packet = np.moveaxis(np.asarray(iq), axis, 0)
    r1 = np.sum(np.conj(packet[:-1]) * packet[1:], axis=0)
    return -c * prf / (4 * np.pi * f_echo) * np.angle(r1)
