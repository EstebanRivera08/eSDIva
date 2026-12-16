"""Diverging-wave sequence -> RF -> IQ -> image, with both the built-in and a
hand-written beamformer.

This is the skeleton of an imaging study: build the transmit events, acquire RF for
all of them, demodulate every channel to IQ, then reconstruct (the standard pipeline,
RF -> RF2IQ -> DAS -> beamformed IQ). The last cell reconstructs the same data with a dozen
lines of NumPy to show exactly what the RF output contains -- that is the entry
point for a custom beamformer (Fourier migration, model-based, learned, ...).

Sized to run in a couple of minutes. A real study needs a denser phantom (5-10
scatterers per resolution cell), more events, and out_path checkpointing.

Cells are marked with `# %%`, so this runs as a script and maps one-to-one onto
notebook cells.
"""

# %% Imports
import numpy as np
import matplotlib.pyplot as plt

import esdiva.transducers as transducers
from esdiva.reception import Reception
from esdiva.beamforming import DAS, RF2IQ
from esdiva.utilities import make_phantom, to_dB, tone_burst

C = 1540.0
FC = 5e6
FS = 100e6

# %% Probe pair and pulse model
tx = transducers.LinearArrayTransducer(
    n_elements=32,
    element_width_mm=0.30,
    element_height_mm=5.0,
    kerf_mm=0.03,
    no_sub_x=1,
    no_sub_y=3,
    frequency_Hz=FC,
)
rx = tx.copy()  # never share one object: receive weights are per channel

burst = tone_burst(FC, n_cycles=2, fs=FS)  # Hann-windowed sine at FC.
excitation = burst.copy()
tx.impulse_response = burst
rx.impulse_response = burst

# %% Transmit events
# A diverging wave is a spherical wavefront from a virtual source BEHIND the array
# (z < 0). Element e simply fires at its travel time from that source, referenced to
# the earliest element. Spread the sources so every corner of the image box lies
# inside every event's cone -- derive that per probe, never copy a layout.
VIRTUAL_SOURCES_MM = np.array([[-6.0, 0.0, -12.0], [6.0, 0.0, -12.0]])
centers = tx.element_centers  # (E, 3) in metres

events = []
for vs_mm in VIRTUAL_SOURCES_MM:
    d = np.linalg.norm(centers - vs_mm * 1e-3, axis=1) / C
    events.append(
        {
            "delays": (d - d.min()).astype(np.float32),
            "apodization": np.ones(len(centers), np.float32),
        }
    )

# %% Phantom
# Speckle comes from many sub-wavelength scatterers at RANDOM positions; a regular
# lattice would return coherent lattice echoes instead. Amplitudes are N(0,1) scaled
# by the local echogenicity, so a zero region is anechoic.
BOX_MM = {"x_extent": [-6.0, 6.0], "y_extent": [-0.5, 0.5], "z_extent": [10.0, 25.0]}
pos_mm, amp = make_phantom(BOX_MM, n_scatterers=600, seed=0)

# Two bright wires, to have a resolvable target next to the speckle.
wires_mm = np.array([[0.0, 0.0, 15.0], [2.0, 0.0, 20.0]])
pos_mm = np.vstack([pos_mm, wires_mm])
amp = np.concatenate([amp, np.full(len(wires_mm), 3.0)])

# %% Acquire
# Add out_path="rf_store" for a long run: each event is checkpointed on completion,
# a re-run resumes, and a changed configuration refuses instead of mixing data.
sim = Reception(tx, rx, fs=FS, c=C, excitation=excitation, method="spectral")
rf, coords = sim.sequence_rf(pos_mm, amp, events)  # (N_events, Erx, Nt)
t0_ev = np.asarray(coords["t0_per_event"], float)
print(f"RF: {rf.shape} (events, rx channels, samples)   dt = {coords['dt']:.3e} s")

# %% IQ of every channel, then the built-in beamformer
# RF2IQ mixes each event against its own t0 and returns the IQ with its timing (coords
# now holds fc). DAS reads each channel at t_tx + t_rx, puts back the carrier phase the
# demodulation removed, and sums the events coherently (complex IQ: summing envelopes
# would throw the phase away and blur the result). t_offset_s stays 0 -- t0 is already
# the beamforming reference. One elevation plane: an axis is collapsed with a step
# larger than its extent (the axes are built with np.arange, so dy = 0 is not allowed).
iq_rf, coords_iq = RF2IQ(rf, coords, FC)  # (N_events, Erx, Nt), complex
GRID_MM = {
    "x_extent": [-6.0, 6.0],
    "y_extent": [0.0, 0.5],
    "z_extent": [10.0, 25.0],
    "dx": 0.15,
    "dy": 1.0,
    "dz": 0.15,
}
iq, axes = DAS(
    iq_rf,
    coords_iq,
    tx,  # The arrays given to Reception: who fired ...
    rx,  # ... and who listened.
    GRID_MM,
    events,
    c=C,
    fnum=1.0,
    rx_apodization="rect",  # element directivity already tapers the aperture
)
bmode_db = to_dB(np.abs(iq[:, 0, :]))

# %% The same image from scratch -- the custom-beamformer entry point
# Everything a reconstruction needs: the IQ[event, channel, sample], the per-event
# time origin, dt, fc and the element positions in metres. The transmit time is the
# earliest wavelet of the firing elements, so only the delays are needed.
x_mm, z_mm = axes["x_mm"], axes["z_mm"]
X, Z = np.meshgrid(x_mm, z_mm, indexing="ij")
voxels_m = np.stack([X.ravel(), np.zeros(X.size), Z.ravel()], axis=1) * 1e-3
n_samples = np.arange(rf.shape[-1])
to_elements = np.linalg.norm(voxels_m[:, None] - centers[None], axis=2) / C  # (V, E)

iq_manual = np.zeros(len(voxels_m), complex)
for e, event in enumerate(events):
    tau = event["delays"] - event["delays"].max()  # firing instants, s
    t_tx = np.min(tau[None, :] + to_elements, axis=1)  # earliest wavelet
    for ch in range(len(centers)):
        t_read = t_tx + to_elements[:, ch]
        idx = (t_read - t0_ev[e]) / coords["dt"]  # NO pulse-lag term
        reading = np.interp(idx, n_samples, iq_rf[e, ch].real) + 1j * np.interp(
            idx, n_samples, iq_rf[e, ch].imag
        )
        # Receive aperture F# = 1: only elements within z / 2 of the voxel across x.
        inside = np.abs(voxels_m[:, 0] - centers[ch, 0]) <= voxels_m[:, 2] / 2
        iq_manual += inside * reading * np.exp(2j * np.pi * FC * t_read)  # carrier back

bmode_manual_db = to_dB(np.abs(iq_manual.reshape(X.shape)))
print(
    f"DAS vs hand-written: {np.abs(np.abs(iq_manual.reshape(X.shape)) - np.abs(iq[:, 0])).max() / np.abs(iq).max():.2%} of the peak"
)

# %% Compare
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
extent = [x_mm[0], x_mm[-1], z_mm[-1], z_mm[0]]
for ax, img, title in (
    (ax1, bmode_db, "DAS"),
    (ax2, bmode_manual_db, "hand-written DAS"),
):
    ax.imshow(img.T, extent=extent, vmin=-30, vmax=0, cmap="gray", aspect="equal")
    ax.set(xlabel="x (mm)", title=title)
ax1.set_ylabel("z (mm)")
fig.tight_layout()
plt.show()
