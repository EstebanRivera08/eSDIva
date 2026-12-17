"""Baseband IQ demodulation of RF data and the inverse up-mixing.

Inspired, with `DAS`, by the MUST toolbox of D. Garcia and colleagues
(https://www.biomecardio.com/MUST/).
"""

import warnings

import numpy as np
import numpy.typing as npt
from scipy.signal import filtfilt, firwin


def _sample_times(coords: dict, shape: tuple[int, ...], dt: float) -> npt.NDArray:
    """Absolute time of every sample (s), broadcastable against an array of `shape`.

    Time runs along the last axis. When `coords` has one start time per transmit
    event (`"t0_per_event"`), the events run along axis -3, as in the
    `(events, channels, time)` RF of `Reception.sequence_rf`; with a leading frame
    axis `(frames, events, channels, time)` it may also hold one value per event of
    every frame, frame after frame (as `DAS` reads it).
    """
    n = shape[-1]
    if "t0_per_event" in coords and len(shape) >= 3:
        t0 = np.asarray(coords["t0_per_event"], dtype=np.float64)
        if t0.size == shape[-3]:
            t0 = t0.reshape((-1, 1, 1))
        elif t0.size == np.prod(shape[:-2]):
            t0 = t0.reshape((*shape[:-2], 1, 1))
        else:
            raise ValueError(
                f"coords has {t0.size} t0_per_event values but the data has "
                f"{shape[-3]} events (axis -3) in {shape[:-3] or 'no'} frames."
            )
    else:
        t0 = np.float64(coords["t0"])
    return t0 + np.arange(n) * dt


def RF2IQ(
    rf: npt.NDArray[np.floating],
    coords: dict,
    f_demod: float,
    *,
    decimation: int = 1,
    numtaps: int = 101,
) -> tuple[npt.NDArray[np.complexfloating], dict]:
    """Demodulate real RF to complex baseband IQ: mix, low-pass, decimate.

    An RF echo is a fast oscillation at the centre frequency fc inside a slow
    envelope. IQ data separates the two: its magnitude is the envelope (what a
    B-mode image shows) and its angle is the echo phase (what Doppler uses).
    Three steps, along time (the last axis):

    1. mix: multiply by e^(-j 2π f_demod t), with `f_demod` usually the probe's
       centre frequency fc. This moves the echo spectrum from ±fc to near 0 and
       -2·fc. `t` is the *absolute* time of each sample, `t0 + n·dt`, so every
       channel and every transmit event is demodulated against the same clock;
       the beamformer relies on it ([DAS][esdiva.beamforming.DAS]);
    2. low-pass: a zero-phase FIR filter (cutoff `f_demod`, applied forward and
       backward, so it adds no delay) removes the copy at -2·fc. The result is
       multiplied by 2, because a real cosine splits its amplitude between +fc and
       -fc and only +fc is kept;
    3. decimate: the signal is now slow, so every `decimation`-th sample is enough.
       [DAS][esdiva.beamforming.DAS] interpolates linearly between IQ samples, so
       keep the IQ rate at about 5x the echo bandwidth or more (a 2-cycle pulse has
       a bandwidth close to fc): measured, the image peak loses 1.5 % at 5x and 8 %
       at 2.5x.

    Parameters
    ----------
    rf : numpy.ndarray
        Real RF data, time along the last axis, e.g. `(events, channels, time)`
        from `Reception.sequence_rf`.
    coords : dict
        Timing of `rf`: `"dt"` (sample period, s) and `"t0"` (absolute time of the
        first sample, s), or `"t0_per_event"` (one start time per event, events
        along axis -3). The `coords` returned by the reception simulators.
    f_demod : float
        Demodulation frequency (Hz), `0 < f_demod < fs/2` with `fs = 1/dt`. Usually
        the probe's centre frequency (`probe.fc`); it is recorded in `coords_iq`
        because the beamformer must undo exactly this mixing, whatever its value.
    decimation : int, default: 1
        Keep every `decimation`-th sample after the low-pass filter.
    numtaps : int, default: 101
        Length of the FIR low-pass filter.

    Returns
    -------
    iq : numpy.ndarray
        Complex baseband IQ, same shape as `rf` except the time axis, divided by
        `decimation`.
    coords_iq : dict
        A copy of `coords` describing `iq`: `"dt"` multiplied by `decimation`, and
        `"f_demod"` set (the beamformer needs it to restore the echo phase).

    Raises
    ------
    ValueError
        If `f_demod` is not in `(0, fs/2)`, `decimation` is not a positive integer, or
        `"t0_per_event"` does not match the number of events.

    Warns
    -----
    UserWarning
        If `fs < 3·f_demod`: the copy that mixing puts at -2·f_demod then folds
        back inside the low-pass band and corrupts the IQ.
    """
    dt = float(coords["dt"])
    fs = 1.0 / dt
    fc = float(f_demod)
    if not 0 < fc < fs / 2:
        raise ValueError(f"f_demod must satisfy 0 < f_demod < fs/2, got {fc}, fs={fs}.")
    if int(decimation) != decimation or decimation < 1:
        raise ValueError(f"decimation must be an integer >= 1, got {decimation}.")
    if fs < 3 * fc:
        warnings.warn(
            f"RF2IQ: fs = {fs / 1e6:.3g} MHz < 3·f_demod = {3 * fc / 1e6:.3g} MHz, so the "
            "mixing copy at -2·fc folds into the low-pass band. Sample finer.",
            stacklevel=2,
        )
    rf = np.asarray(rf)
    mixed = rf * np.exp(-2j * np.pi * fc * _sample_times(coords, rf.shape, dt))
    taps = firwin(numtaps, cutoff=fc, fs=fs)
    # filtfilt pads each end by 3·numtaps samples; a short record gets a shorter pad
    # instead of an error.
    padlen = min(3 * numtaps, rf.shape[-1] - 1)
    iq = 2.0 * filtfilt(taps, 1.0, mixed, axis=-1, padlen=padlen)
    coords_iq = dict(coords, dt=dt * int(decimation), f_demod=fc)
    return iq[..., :: int(decimation)], coords_iq


def IQ2RF(
    iq: npt.NDArray[np.complexfloating], coords: dict
) -> tuple[npt.NDArray[np.floating], dict]:
    """Up-mix baseband IQ back to real RF: RF(t) = Re{IQ(t) · e^(+j 2π f_demod t)}.

    The inverse of the mixing step of [RF2IQ][esdiva.beamforming.RF2IQ]: the echo
    band moves from 0 Hz back to the carrier, at the absolute time `t = t0 + n·dt` of each
    sample. The RF has the IQ sampling rate, so `1/dt` must exceed
    2·(f_demod + half the echo bandwidth) for the RF to be free of aliasing; do not
    decimate the IQ you want to turn back into RF.

    Parameters
    ----------
    iq : numpy.ndarray
        Complex baseband IQ, time along the last axis.
    coords : dict
        Timing of `iq` as returned by `RF2IQ`: `"dt"`, `"t0"` or `"t0_per_event"`,
        and `"f_demod"` (the demodulation frequency, Hz).

    Returns
    -------
    rf : numpy.ndarray
        Real RF, same shape as `iq`.
    coords_rf : dict
        A copy of `coords` without `"f_demod"` (the data is RF again).
    """
    iq = np.asarray(iq)
    fc = float(coords["f_demod"])
    t = _sample_times(coords, iq.shape, float(coords["dt"]))
    coords_rf = {key: value for key, value in coords.items() if key != "f_demod"}
    return np.real(iq * np.exp(2j * np.pi * fc * t)), coords_rf
