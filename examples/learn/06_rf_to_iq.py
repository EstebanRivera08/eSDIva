"""Learn 06 — From RF to IQ: envelope and phase of an echo.

An RF echo is a fast oscillation at the centre frequency fc inside a slow envelope.
The envelope says *how strong* the echo is (this is what a B-mode image shows); the
phase says *where inside the wavelength* it is (this is what Doppler and coherent
compounding use). The real RF mixes both. IQ data separates them: a complex signal
s_IQ(t) = I(t) + j·Q(t), with envelope |s_IQ| and phase angle(s_IQ).

Classical IQ demodulation (what scanners do in hardware) has three steps:
  1. mix:        multiply the RF by e^(−j 2π fc t), which moves the echo spectrum
                 from ±fc to 0 and −2·fc;
  2. low-pass:   keep the band around 0, remove the copy at −2·fc;
  3. decimate:   the band is now narrow, so far fewer samples are needed.

No complex numbers are needed to do the mixing. Euler's formula splits the exponential
into a cosine and a sine:

    RF · e^(−j 2π fc t) = RF · cos(2π fc t) − j · RF · sin(2π fc t)

so, after the low-pass (×2, see below),

    I(t) = 2 · lowpass[ RF · cos(2π fc t) ]       the "In-phase" part
    Q(t) = 2 · lowpass[ −RF · sin(2π fc t) ]      the "Quadrature" part

The two reference waves are the same oscillation shifted by a quarter period
(90°, π/2): this is what "in phase and quadrature" means. Two real multiplications
by two shifted oscillators, then a low-pass, give I and Q; the complex number
I + j·Q is only a compact way to store the pair.

**Why IQ: half the samples.** A real RF echo with a 100 % bandwidth (from fc/2 to
1.5·fc) is usually sampled at 4·fc. Its IQ only has to cover a band of width fc
around 0 Hz, so one (I, Q) pair per period is enough: 2·fc numbers per second
instead of 4·fc, a factor 2 less data with no loss of information, as long as the
echo stays inside that band. Hardware can do this without any multiplier: at
fs = 4·fc two consecutive samples are a quarter period apart (90°), so they already
play the roles of I and Q (up to a sign and a known rotation). Keeping 4 samples per
period is called "200 %" sampling, keeping 2 of every 4 "100 %" sampling.

A second route exists: `scipy.signal.hilbert` gives the *analytic signal*, the RF
with its negative frequencies removed. It is the same information, still centred at fc:

    baseband IQ  =  analytic signal × e^(−j 2π fc t)   (then low-pass, decimate)

Both give the same envelope, as the figure shows. Scanners use the mix-and-filter
route because it works sample by sample as the data stream in (a short filter), and
its narrow band can be decimated; `hilbert` needs the whole record at once (an FFT).

**What we use in these lessons.** `esdiva.beamforming.RF2IQ`, which does the three
steps in one call, on every channel, and returns the IQ with its timing (`coords`, now
holding `fc`). This is the standard pipeline of ultrafast and Doppler imaging:

    RF channel data → RF2IQ (along time) → DAS (Learn 09) → beamformed IQ images

You will see: how mixing and low-pass give I and Q, the same envelope from both routes,
and where the echo's energy sits in frequency.

Docs: https://estebanrivera08.github.io/eSDIva/user-guide/reception/
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import filtfilt, firwin, hilbert

from esdiva.beamforming import RF2IQ
from esdiva.reception import Reception
from esdiva.transducers import LinearArrayExample
from esdiva.utilities import tone_burst

FS = 100e6
DECIMATION = 4  # 100 MHz → 25 MHz: still wider than the IQ band.

# %% One scatterer at 20 mm, same probe as Learn 05
tx = LinearArrayExample()
tx.compute_delays(focus_mm=[0, 0, 20])
tx.impulse_response = tone_burst(tx.fc, n_cycles=2, fs=FS)
rx = LinearArrayExample()
rx.impulse_response = tx.impulse_response
sim = Reception(tx, rx, fs=FS, excitation=tone_burst(tx.fc, n_cycles=1, fs=FS))
rf, coords = sim.pulse_echo_rf(np.array([[0.0, 0.0, 20.0]]), np.array([1.0]))
rf = rf[rf.shape[0] // 2]  # Keep the centre channel: one RF trace.
t = coords["t0"] + np.arange(rf.size) * coords["dt"]  # Absolute time (s).
FC = tx.fc

# %% [markdown]
# The time axis must be *absolute* (`t0` included) for the mixing step: the phase of
# e^(−j 2π fc t) then means the same thing on every channel, which DAS relies on.

# %% Route 1 — analytic signal (only to compare)
analytic = hilbert(rf)

# %% Route 2 — classical IQ: mix, low-pass, decimate
mixed = rf * np.exp(-2j * np.pi * FC * t)  # Spectrum moves: +fc → 0, −fc → −2·fc.
lowpass = firwin(numtaps=101, cutoff=FC, fs=FS)  # Keeps |f| < fc, removes −2·fc.
# ×2 restores the amplitude: a real cosine splits its energy over ±fc, and we kept one.
iq = 2 * filtfilt(lowpass, 1.0, mixed)  # filtfilt: zero-phase, so no extra delay.
iq_dec, t_dec = iq[::DECIMATION], t[::DECIMATION]

# %% The two routes agree
peak = np.abs(analytic).max()
error = np.abs(np.abs(iq) - np.abs(analytic)).max() / peak
print(f"Envelope difference IQ vs Hilbert: {100 * error:.2f} % of the peak")
print(f"Samples: RF {rf.size}, decimated IQ {iq_dec.size}")
assert error < 0.02, "The two envelopes should match within ~1 %."

# Up-mixing returns the RF: RF(t) = Re{ s_IQ(t) · e^(+j 2π fc t) }.
rf_back = np.real(iq * np.exp(2j * np.pi * FC * t))
print(f"RF recovered from IQ: {100 * np.abs(rf_back - rf).max() / peak:.2f} % error")

# %% The same in one call: RF2IQ does mix, low-pass and decimate
iq_fn, coords_iq = RF2IQ(rf, coords, FC, decimation=DECIMATION)  # coords_iq["f_demod"] = FC.
np.testing.assert_allclose(iq_fn, iq_dec, rtol=1e-6, atol=1e-6 * peak)
print("RF2IQ matches the manual route.")

# %% Plot: time signals and spectra
f_MHz = np.fft.fftshift(np.fft.fftfreq(rf.size, 1 / FS)) / 1e6


def spectrum_db(s):
    spectrum = np.abs(np.fft.fftshift(np.fft.fft(s)))
    return 20 * np.log10(spectrum / spectrum.max() + 1e-12)  # Each curve peaks at 0 dB.


window_us = t[np.argmax(np.abs(analytic))] * 1e6 + np.array([-0.4, 0.4])
fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(16, 4.5))
# Thin: the raw products, still oscillating at 2·fc. Thick: after the low-pass.
ax0.plot(t * 1e6, 2 * mixed.real / peak, color="C0", lw=0.7, alpha=0.6)
ax0.plot(t * 1e6, 2 * mixed.imag / peak, color="C1", lw=0.7, alpha=0.6)
ax0.plot(t * 1e6, iq.real / peak, color="C0", lw=2.5, label="I = RF·cos, low-passed")
ax0.plot(t * 1e6, iq.imag / peak, color="C1", lw=2.5, label="Q = −RF·sin, low-passed")
ax0.plot(t * 1e6, np.abs(iq) / peak, "k:", label="envelope √(I² + Q²)")
ax0.set(
    xlabel="Time (µs)", ylabel="Normalised amplitude", title="Mixing, then low-pass"
)
ax0.set_xlim(window_us)
ax0.legend(fontsize=8)
ax1.plot(t * 1e6, rf / peak, color="0.6", label="RF")
ax1.plot(t * 1e6, np.abs(analytic) / peak, "k", label="|analytic| (Hilbert)")
ax1.plot(t_dec * 1e6, np.abs(iq_dec) / peak, "o", ms=4, label="|IQ|, 1 sample in 4")
ax1.set(xlabel="Time (µs)", title="Hilbert and IQ: same envelope")
ax1.set_xlim(window_us)
ax1.legend(fontsize=8)
ax2.plot(f_MHz, spectrum_db(rf), color="0.6", label="RF: bands at ±fc")
ax2.plot(f_MHz, spectrum_db(analytic), "k--", label="analytic: +fc only")
ax2.plot(f_MHz, spectrum_db(iq), label="IQ: shifted to 0 Hz")
ax2.axvline(FC / 1e6, color="0.8", lw=0.8)
ax2.set(
    xlabel="Frequency (MHz)", ylabel="dB", title="Where the energy sits", ylim=(-60, 3)
)
ax2.legend(fontsize=8, loc="lower left")
plt.tight_layout()
plt.show()

# %% [markdown]
# **Where next.** Learn 07 uses the envelope to measure a PSF; Learn 09 delays and sums
# the IQ channels into an image; Learn 11 reads the *phase* of that IQ image from image
# to image to measure blood velocity.
