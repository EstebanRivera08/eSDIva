"""Learn 09 — Ultrafast imaging and delay-and-sum (DAS).

In Learn 08 the array focused on transmit AND on receive, one line at a time: the
focusing happened in the hardware, so the summed signal already was the image line.
Ultrafast imaging works the other way round. One wide, unfocused wave (a plane wave)
lights the whole field at once, every element's echo is *stored*, and the focusing on
receive is done afterwards in software, for every pixel. One transmit gives a whole
image, hence thousands of images per second.

After that one transmit, every element has recorded the echoes of the whole medium
(Learn 05). To know how bright a pixel r is, ask: *when would an echo from r reach element e?*

    t(r, e) = t_tx(r) + t_rx(r, e)
    t_tx(r) = min_k ( τ_k + |r − r_k| / c )   (time for the transmitted wave to reach r)
    t_rx(r, e) = |r − r_e| / c                (time for the echo to travel back to e)

Each element k fires a small spherical wave at its own delay τ_k; the transmitted wave
reaches r with the first of them. For a 0° plane wave (all τ_k = 0) this is about z/c;
the same rule gives the right time for steered and diverging waves too, from the delays
alone (a focused wave also needs its focus: see `help(DAS)`).

Read each channel at that time (interpolating between samples), weight it by a receive
apodization and sum over the elements:

    image(r) = Σ_e  w_e · s_e( t_tx(r) + t_rx(r, e) )

If a scatterer sits at r, all those samples are the same echo, in phase, and add up.
Elsewhere they come from different echoes with random phases and partly cancel. In
the channel data this is reading along the hyperbola of Learn 05. eSDIva's
`coords["t0"]` is set so an echo peaks at its geometric round-trip time, so no extra
pulse-lag correction is needed.

**DAS on IQ, the standard pipeline.** We first demodulate every channel to IQ with
`RF2IQ` (Learn 06), then beamform the IQ:

    RF channel data → RF2IQ (along time) → DAS → beamformed IQ image

One thing changes. IQ has lost the carrier: shifting an RF trace by a delay τ also
turns its carrier by 2π·fc·τ, but shifting IQ only moves the envelope. Each channel
is read at a different τ, so without a correction the channels would add with
scattered phases. DAS multiplies each reading by e^(+j 2π fc τ), the carrier phase at
its read time, which is why it needs fc (it reads it from the IQ's `coords`). The
image is then complex: its magnitude is the B-mode envelope, its phase is what Doppler
needs (Learn 11).

`esdiva.beamforming.DAS` does this for every pixel, for any transmit (it reads the
delays you fired with), with a depth-dependent receive aperture (F-number). Below we
compute one pixel by hand, on RF and on IQ, and check `DAS` gives the same.

You will see: the channel data with the DAS delay curve of one pixel, and the image
of three scatterers from a single plane wave.

Docs: https://estebanrivera08.github.io/eSDIva/user-guide/reception/
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np

from esdiva.beamforming import DAS, RF2IQ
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
}

scatterers_mm = np.array([[0.0, 0.0, 20.0], [-4.0, 0.0, 15.0], [4.0, 0.0, 25.0]])
sim = Reception(
    probe, probe.copy(), c=C, fs=FS, excitation=tone_burst(FC_HZ, n_cycles=1, fs=FS)
)
rf, coords = sim.sequence_rf(scatterers_mm, np.ones(3), [event])  # (1 event, 64, Nt).
t0 = coords.get("t0_per_event", [coords["t0"]])[0]
dt = coords["dt"]

# %% One pixel by hand: on the middle scatterer
pixel = scatterers_mm[0] * 1e-3  # m
elements = np.asarray(probe.element_centers)  # (64, 3) m, RF channel order.
t_tx = np.min(np.linalg.norm(pixel - elements, axis=1)) / C  # All τ_k = 0: ≈ z/c.
t_rx = np.linalg.norm(pixel - elements, axis=1) / C
samples = (t_tx + t_rx - t0) / dt  # Fractional sample index on each channel.
channel = np.arange(rf.shape[2])
by_hand = sum(np.interp(samples[e], channel, rf[0, e]) for e in range(64))

# %% The same pixel on IQ: read each channel, then restore the carrier phase
iq, coords_iq = RF2IQ(rf, coords, FC_HZ)  # Every channel to IQ (Learn 06).
tau = t_tx + t_rx  # Read time on each channel (s).
readings = [
    np.interp(samples[e], channel, iq[0, e].real)
    + 1j * np.interp(samples[e], channel, iq[0, e].imag)
    for e in range(64)
]
by_hand_iq = sum(readings * np.exp(2j * np.pi * FC_HZ * tau))  # e^(+j 2π fc τ).

# %% Same pixel with DAS (rect apodization, whole aperture, to match the sums)
grid = {
    "x_extent": [-0.1, 0.1],
    "y_extent": [-0.1, 0.1],
    "z_extent": [19.9, 20.1],
    "dx": 0.1,
    "dy": 0.1,
    "dz": 0.1,
}  # A tiny grid whose centre voxel is the pixel.
kw = {"c": C, "fnum": 1e-3, "rx_apodization": "rect"}  # Tiny F#: every element.
ix, iy, iz = 1, 1, 1  # The centre voxel, (0, 0, 20) mm.
by_das = DAS(rf, coords, probe, probe, grid, [event], **kw)[0][ix, iy, iz]
by_das_iq = DAS(iq, coords_iq, probe, probe, grid, [event], **kw)[0][ix, iy, iz]
print(f"RF pixel: by hand {by_hand:.4g}   DAS {by_das:.4g}")
print(f"IQ pixel: by hand {by_hand_iq:.4g}   DAS {by_das_iq:.4g}")
np.testing.assert_allclose(by_das, by_hand, rtol=1e-3)
np.testing.assert_allclose(by_das_iq, by_hand_iq, rtol=1e-3)

# %% Full image with DAS on IQ (Hann apodization, F# = 1.5)
grid = {
    "x_extent": [-8, 8],
    "y_extent": [-0.05, 0.05],
    "z_extent": [10, 30],
    "dx": 0.05,
    "dy": 0.1,
    "dz": 0.05,
}
kw = {"c": C, "fnum": 1.5, "rx_apodization": "hann"}
image, axes = DAS(iq, coords_iq, probe, probe, grid, [event], **kw)  # Complex IQ image.
envelope = np.abs(image[:, 0, :])  # (Nx, Nz): the B-mode envelope.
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
