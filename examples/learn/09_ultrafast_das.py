"""Learn 09 — Ultrafast imaging: store the channel data, then delay-and-sum (DAS).

In Learn 08 the array focused on transmit AND on receive, one line at a time: the
focusing happened in the hardware, so the summed signal already was the image line.
Ultrafast imaging works the other way round. One wide, unfocused wave (a plane wave)
lights the whole field at once, every element's echo is *stored*, and the focusing on
receive is done afterwards in software, for every pixel. One transmit gives a whole
image, hence thousands of images per second.

After that one transmit, every element has recorded the echoes of the whole medium
(Learn 05). To know how bright a pixel r is, ask: *when would an echo from r reach element e?*

    t(r, e) = t_tx(r) + t_rx(r, e)
    t_tx(r) = z / c                     (time for a 0° plane wave to reach depth z)
    t_rx(r, e) = |r − r_e| / c          (time for the echo to travel back to element e)

Read each channel at that time (interpolating between samples), weight it by a receive
apodization and sum over the elements:

    image(r) = Σ_e  w_e · s_e( t_tx(r) + t_rx(r, e) )

If a scatterer sits at r, all those samples are the same echo, in phase, and add up.
Elsewhere they come from different echoes with random phases and partly cancel. In
the channel data this is reading along the hyperbola of Learn 05. eSDIva's
`coords["t0"]` is set so an echo peaks at its geometric round-trip time, so no extra
pulse-lag correction is needed.

Sum the *analytic* signal (Learn 06) instead of the RF and the image is complex: its
magnitude is the B-mode envelope, its phase is what Doppler needs. DAS is linear, so
beamforming the real and imaginary parts separately is exact.

`esdiva.beamforming.das_volume` does the same thing for every voxel of a 3-D grid, for
plane, diverging or focused waves, with a depth-dependent receive aperture
(F-number). Below we compute one pixel by hand and check `das_volume` gives the same.

You will see: the channel data with the DAS delay curve of one pixel, and the image
of three scatterers from a single plane wave.

Docs: https://estebanrivera08.github.io/eSDIva/user-guide/reception/
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import hilbert

from esdiva.beamforming import das_volume
from esdiva.reception import Reception
from esdiva.transducers import LinearArrayTransducer
from esdiva.utilities import tone_burst

FC_HZ = 5e6
FS = 100e6
C = 1540.0

# %% Probe and one 0° plane wave (all elements fire at once)
probe = LinearArrayTransducer(
    n_elements=64,
    element_width_mm=0.25,
    element_height_mm=5.0,
    kerf_mm=0.05,
    no_sub_x=1,
    no_sub_y=4,
    frequency_Hz=FC_HZ,
)
probe.impulse_response = tone_burst(FC_HZ, n_cycles=2, fs=FS)
probe.compute_delays(angle_steering_deg=0.0)
event = {
    "delays": np.asarray(probe.delays, np.float32).copy(),
    "apodization": np.ones(64, np.float32),
    "angles_deg": 0.0,  # Tells das_volume the wavefront shape: a plane wave.
}

scatterers_mm = np.array([[0.0, 0.0, 20.0], [-4.0, 0.0, 15.0], [4.0, 0.0, 25.0]])
sim = Reception(
    probe, probe.copy(), c=C, fs=FS, excitation=tone_burst(FC_HZ, n_cycles=1, fs=FS)
)
rf, coords = sim.sequence_rf(scatterers_mm, np.ones(3), [event])  # (1 event, 64, Nt).
analytic = hilbert(rf, axis=-1)  # Learn 06: I + jQ along time.
t0 = coords.get("t0_per_event", [coords["t0"]])[0]
dt = coords["dt"]

# %% One pixel by hand: on the middle scatterer
pixel = scatterers_mm[0] * 1e-3  # m
elements = np.asarray(probe.element_centers)  # (64, 3) m, RF channel order.
t_tx = pixel[2] / C
t_rx = np.linalg.norm(pixel - elements, axis=1) / C
samples = (t_tx + t_rx - t0) / dt  # Fractional sample index on each channel.
channel = np.arange(analytic.shape[2])
by_hand = sum(
    np.interp(samples[e], channel, analytic[0, e].real)
    + 1j * np.interp(samples[e], channel, analytic[0, e].imag)
    for e in range(64)
)

# %% Same pixel with das_volume (rect apodization, whole aperture, to match the sum)
grid = {
    "x_extent": [-0.1, 0.1],
    "y_extent": [-0.1, 0.1],
    "z_extent": [19.9, 20.1],
    "dx": 0.1,
    "dy": 0.1,
    "dz": 0.1,
}  # A tiny grid whose centre voxel is the pixel.
kw = {"c": C, "fnum": 1e-3, "rx_apodization": "rect"}  # Tiny F#: every element.
I_re, axes = das_volume(analytic.real, coords, [event], probe, grid, **kw)
Q_im, _ = das_volume(analytic.imag, coords, [event], probe, grid, **kw)
ix, iy, iz = (
    np.argmin(np.abs(axes[k] - v)) for k, v in zip(["x_mm", "y_mm", "z_mm"], [0, 0, 20])
)
by_das = complex(I_re[ix, iy, iz], Q_im[ix, iy, iz])
print(f"|pixel| by hand {abs(by_hand):.4g}   das_volume {abs(by_das):.4g}")
np.testing.assert_allclose(abs(by_das), abs(by_hand), rtol=1e-3)

# %% Full image with das_volume (Hann apodization, F# = 1.5)
grid = {
    "x_extent": [-8, 8],
    "y_extent": [-0.05, 0.05],
    "z_extent": [10, 30],
    "dx": 0.05,
    "dy": 0.1,
    "dz": 0.025,
}
kw = {"c": C, "fnum": 1.5, "rx_apodization": "hann"}
I_re, axes = das_volume(analytic.real, coords, [event], probe, grid, **kw)
Q_im, _ = das_volume(analytic.imag, coords, [event], probe, grid, **kw)
envelope = np.abs(I_re[:, 0, :] + 1j * Q_im[:, 0, :])  # (Nx, Nz).
bmode_db = 20 * np.log10(np.maximum(envelope / envelope.max(), 1e-3))

# %% Plot: the delay curve on the channel data, and the image
t_us = (t0 + channel * dt) * 1e6
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.imshow(
    rf[0].T / np.abs(rf).max(),
    aspect="auto",
    cmap="RdBu",
    extent=[0, 63, t_us[-1], t_us[0]],
)
ax1.plot(np.arange(64), (t_tx + t_rx) * 1e6, "k--", label="t_tx + t_rx for the pixel")
ax1.set(
    xlabel="Receive element", ylabel="Time (µs)", title="DAS reads along this curve"
)
ax1.legend()
x, z = axes["x_mm"], axes["z_mm"]
ax2.imshow(bmode_db.T, cmap="gray", vmin=-60, extent=[x[0], x[-1], z[-1], z[0]])
ax2.set(xlabel="x (mm)", ylabel="Depth (mm)", title="One plane wave, DAS (60 dB)")
plt.tight_layout()
plt.show()

# %% [markdown]
# **A detail you may notice.** Each point has a faint copy about 1 mm below it. It
# comes from the sharp edges of the transmitting aperture: all 64 elements fire with
# the same amplitude, and the aperture ends send their own weak "edge waves". Try
# `"apodization": np.hanning(64)` in the event: the tapered edges remove the copy
# (here from -19 dB to below -70 dB), at the price of a slightly wider PSF.
#
# **Where next.** One plane wave is fast, but nothing focuses on transmit, so the image
# is blurrier than Learn 08's focused lines. Learn 10 images a tissue phantom both ways
# and sums several steered plane waves to bring the transmit focus back everywhere:
# *coherent compounding*.
