"""Baseband IQ demodulation of RF data and the inverse up-mixing."""

import warnings

import numpy as np
import numpy.typing as npt
from scipy.signal import filtfilt, firwin


def _time_axis(n: int, dt: float, t0: float, axis: int, ndim: int) -> npt.NDArray:
    """Absolute sample times, shaped to broadcast along `axis`."""
    shape = [1] * ndim
    shape[axis] = n
    return (t0 + np.arange(n) * dt).reshape(shape)


def RF2IQ(
    rf: npt.NDArray[np.floating],
    fs: float,
    fc: float,
    *,
    t0: float = 0.0,
    decimation: int = 1,
    numtaps: int = 101,
    axis: int = -1,
) -> npt.NDArray[np.complexfloating]:
    """Demodulate real RF to complex baseband IQ: mix, low-pass, decimate.

    An RF echo is an oscillation at the centre frequency `fc` inside a slow envelope.
    Baseband IQ separates the two: its magnitude is the envelope (B-mode) and its
    angle is the echo phase (Doppler, coherent compounding). Three steps:

    1. mix: multiply by e^(-j 2π fc t), moving the RF spectrum from ±fc to 0 and
       -2·fc. `t = t0 + n/fs` is the *absolute* time, so the demodulation phase is
       the same reference on every channel and transmit event, as DAS requires.
       In real terms this is two multiplications: I = RF·cos(2π fc t) and
       Q = -RF·sin(2π fc t), two oscillators 90° apart (in phase and quadrature);
    2. low-pass: a zero-phase FIR (`firwin` cutoff `fc`, applied with `filtfilt`,
       so no group delay) removes the copy at -2·fc. The result is multiplied by 2
       because a real cosine splits its amplitude over ±fc and only +fc is kept;
    3. decimate: the band is now narrow around 0 Hz, so every `decimation`-th
       sample is kept.

    This equals the analytic signal (`scipy.signal.hilbert(rf)`) multiplied by
    e^(-j 2π fc t), low-passed: same envelope, phase shifted by the known 2π fc t.
    When beamforming decimated IQ, each delayed sample must be rotated back by
    e^(+j 2π fc τ), with τ its delay, or the channel phases no longer line up.

    Parameters
    ----------
    rf : numpy.ndarray
        Real RF data, any shape; time runs along `axis`.
    fs : float
        RF sampling frequency (Hz).
    fc : float
        Demodulation (centre) frequency (Hz), `0 < fc < fs/2`.
    t0 : float, default: 0.0
        Absolute time of the first RF sample (s), e.g. `coords["t0"]` from
        reception.
    decimation : int, default: 1
        Keep every `decimation`-th sample after low-pass filtering.
    numtaps : int, default: 101
        Length of the FIR low-pass filter.
    axis : int, default: -1
        Time axis of `rf`.

    Returns
    -------
    numpy.ndarray
        Complex baseband IQ. Sample n along `axis` is at time
        `t0 + n * decimation / fs`.

    Raises
    ------
    ValueError
        If `fc` is not in `(0, fs/2)` or `decimation` is not a positive integer.

    Warns
    -----
    UserWarning
        If `fs < 3·fc`: the copy that mixing puts at -2·fc then folds back to
        fs - 2·fc, inside the low-pass band (|f| < fc), and corrupts the IQ. Sample
        finer; for an image demodulated along depth, `fs = c/(2·dz)`, so use a
        smaller depth step dz.
    """
    if not 0 < fc < fs / 2:
        raise ValueError(f"fc must satisfy 0 < fc < fs/2, got fc={fc}, fs={fs}.")
    if int(decimation) != decimation or decimation < 1:
        raise ValueError(f"decimation must be an integer >= 1, got {decimation}.")
    if fs < 3 * fc:
        warnings.warn(
            f"RF2IQ: fs = {fs / 1e6:.3g} MHz < 3·fc = {3 * fc / 1e6:.3g} MHz, so the "
            "mixing copy at -2·fc folds into the low-pass band. Sample finer "
            "(along depth: fs = c/(2·dz), use a smaller dz).",
            stacklevel=2,
        )
    rf = np.asarray(rf)
    t = _time_axis(rf.shape[axis], 1.0 / fs, t0, axis, rf.ndim)
    mixed = rf * np.exp(-2j * np.pi * fc * t)
    taps = firwin(numtaps, cutoff=fc, fs=fs)
    # filtfilt pads each end by 3·numtaps samples; a short record (an image only a few
    # hundred depth samples long) gets a shorter pad instead of an error.
    padlen = min(3 * numtaps, rf.shape[axis] - 1)
    iq = 2.0 * filtfilt(taps, 1.0, mixed, axis=axis, padlen=padlen)
    return np.take(iq, np.arange(0, iq.shape[axis], int(decimation)), axis=axis)


def IQ2RF(
    iq: npt.NDArray[np.complexfloating],
    fs: float,
    fc: float,
    *,
    t0: float = 0.0,
    axis: int = -1,
) -> npt.NDArray[np.floating]:
    """Up-mix baseband IQ back to real RF: RF(t) = Re{IQ(t) · e^(+j 2π fc t)}.

    The inverse of the mixing step of [RF2IQ][esdiva.beamforming.RF2IQ]. The echo
    band is moved from 0 Hz back to fc at absolute time `t = t0 + n/fs`. The result
    is sampled at the IQ rate, so `fs` must exceed 2·(fc + half the bandwidth) for
    the RF to be free of aliasing; interpolate decimated IQ first if needed.

    Parameters
    ----------
    iq : numpy.ndarray
        Complex baseband IQ; time runs along `axis`.
    fs : float
        Sampling frequency of `iq` (Hz).
    fc : float
        Modulation (centre) frequency used for demodulation (Hz).
    t0 : float, default: 0.0
        Absolute time of the first IQ sample (s).
    axis : int, default: -1
        Time axis of `iq`.

    Returns
    -------
    numpy.ndarray
        Real RF, same shape as `iq`.
    """
    iq = np.asarray(iq)
    t = _time_axis(iq.shape[axis], 1.0 / fs, t0, axis, iq.ndim)
    return np.real(iq * np.exp(2j * np.pi * fc * t))
