"""Learn 10 — Speckle phantom: conventional vs ultrafast imaging, and compounding.

Tissue is modelled as many random point scatterers, far more than one per resolution
cell. Their echoes interfere randomly and form speckle, the grainy texture of every
ultrasound image. An echogenicity map scales the scatterer strengths: 0 inside an
anechoic cyst, > 1 inside a bright lesion. How dark the cyst stays depends on the PSF
side lobes, which leak echoes from the surrounding speckle into it.

We image the same phantom in the two ways we have learned:

- **Conventional** (Learn 08): one focused line per transmit, focusing done by the array.
- **Ultrafast** (Learn 09): one plane wave per image, focusing on receive done with DAS.

One plane wave has no transmit focus, so its image is blurrier. The fix is to send
several plane waves steered at different angles and *add their images*. There are two
ways to add:

- **Coherent compounding**: add the complex (IQ) images, phase included, *before* taking
  the envelope. Where the echoes from all angles are in phase (at the scatterer) they
  reinforce; elsewhere they partly cancel. This rebuilds a transmit focus everywhere:
  sharper image, lower side lobes, better cyst.
- **Incoherent compounding**: take each image's envelope first, then add. Phases are
  gone, so nothing cancels: no gain in sharpness, but the speckle of each angle is a bit
  different, so the sum is smoother (less grainy).

Coherent compounding of plane (or diverging) waves is the standard of ultrafast imaging.
Incoherent sums appear wherever phase is not meaningful between the things you add, for
example power Doppler, which adds the power of many frames.

You will see: a 3-D preview of the phantom, then the map and the four images.

Docs: https://estebanrivera08.github.io/eSDIva/user-guide/phantom-simulation/
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import hilbert

from esdiva.beamforming import das_volume
from esdiva.reception import Reception
from esdiva.transducers import LinearArrayTransducer
from esdiva.utilities import make_phantom, tone_burst

FC_HZ = 5e6
FS = 100e6
C = 1540.0
FOCUS_DEPTH_MM = 25.0
ANGLES_DEG = np.linspace(-10, 10, 7)  # Steering angles of the plane waves.

# %% Echogenicity map on an x-z grid: background 1, cyst 0, lesion 4
box = {"x_extent": [-12, 12], "y_extent": [-1, 1], "z_extent": [12, 38]}  # mm
x, z = np.meshgrid(np.linspace(-12, 12, 256), np.linspace(12, 38, 256), indexing="ij")
echo_map = np.ones_like(x)
echo_map[(x + 4) ** 2 + (z - 25) ** 2 < 3**2] = 0.0  # Cyst: radius 3 mm at x = -4.
echo_map[(x - 4) ** 2 + (z - 25) ** 2 < 2**2] = 4.0  # Lesion: radius 2 mm at x = +4.

# %% [markdown]
# `make_phantom` scatters random points in a box; the echogenicity map scales their
# strength.

# %% Random scatterers: uniform positions, Gaussian amplitudes scaled by the map
# 25 000 scatterers give ~5 per resolution cell, enough for fully developed speckle.
positions_mm, amplitudes = make_phantom(box, 25000, echogenicity_map=echo_map, seed=1)

# %% Probe (the 2-cycle pulse models the piezo response on transmit and receive)
tx = LinearArrayTransducer(
    n_elements=64,
    element_width_mm=0.25,
    element_height_mm=5.0,
    kerf_mm=0.05,
    no_sub_x=1,
    no_sub_y=4,
    frequency_Hz=FC_HZ,
)
tx.impulse_response = tone_burst(FC_HZ, n_cycles=2, fs=FS)
rx = tx.copy()
sim = Reception(tx, rx, c=C, fs=FS, excitation=tone_burst(FC_HZ, n_cycles=2, fs=FS))
sim.show(positions_mm, amplitudes)  # The cyst appears as a hole in the cloud.

# %% Conventional: 33 focused lines (Learn 08)
x_lines_mm = np.linspace(-8, 8, 33)
depth_mm = np.arange(12, 38, 0.02)
conventional = []
for x_line in x_lines_mm:
    envelope, coords = sim.scan_focusline(
        [x_line, 0, FOCUS_DEPTH_MM],
        positions_mm,
        amplitudes,
        FoverD=2.0,
        apodization_type="hanning",
    )
    t = coords["t0"] + np.arange(envelope.size) * coords["dt"]
    conventional.append(np.interp(depth_mm, t * C / 2 * 1e3, envelope))
conventional = np.array(conventional).T

# %% Ultrafast: one plane wave per angle, every channel stored (Learn 09)
events = []
for angle in ANGLES_DEG:
    tx.compute_delays(angle_steering_deg=float(angle))
    events.append(
        {
            "delays": np.asarray(tx.delays, np.float32).copy(),
            "apodization": np.ones(64, np.float32),
            "angles_deg": float(angle),
        }
    )
rf, coords = sim.sequence_rf(positions_mm, amplitudes, events)  # (7, 64, Nt).
analytic = hilbert(rf, axis=-1)  # Learn 06: I + jQ along time.

# %% DAS of each angle separately, keeping the complex (IQ) image
grid = {"x_extent": [-8, 8], "y_extent": [-0.05, 0.05], "z_extent": [12, 38],
        "dx": 0.1, "dy": 0.1, "dz": 0.025}  # fmt: skip
images = []
for i, event in enumerate(events):
    one = {"t0_per_event": [coords["t0_per_event"][i]], "dt": coords["dt"]}
    parts = [
        das_volume(p[i : i + 1], one, [event], tx, grid, c=C)
        for p in (analytic.real, analytic.imag)
    ]
    images.append(parts[0][0][:, 0, :] + 1j * parts[1][0][:, 0, :])  # (Nx, Nz).
axes = parts[0][1]
images = np.array(images)

single = np.abs(images[len(images) // 2])  # The 0° plane wave alone.
coherent = np.abs(images.sum(axis=0))  # Add with phase, then envelope.
incoherent = np.abs(images).sum(axis=0)  # Envelope first, then add.


# %% Display the map and the four images
def to_db(image):
    return 20 * np.log10(np.maximum(image / image.max(), 10 ** (-50 / 20)))


x_mm, z_mm = axes["x_mm"], axes["z_mm"]
das_extent = [x_mm[0], x_mm[-1], z_mm[-1], z_mm[0]]
panels = [
    (echo_map.T, [-12, 12, 38, 12], "Echogenicity map"),
    (
        to_db(conventional),
        [-8, 8, depth_mm[-1], depth_mm[0]],
        "Conventional (33 lines)",
    ),
    (to_db(single).T, das_extent, "Ultrafast, 1 plane wave"),
    (to_db(coherent).T, das_extent, f"{len(events)} plane waves, coherent"),
    (to_db(incoherent).T, das_extent, f"{len(events)} plane waves, incoherent"),
]
fig, axs = plt.subplots(1, 5, figsize=(20, 5), sharey=True)
for ax, (img, extent, title) in zip(axs, panels):
    ax.imshow(img, cmap="gray", extent=extent)
    ax.set(title=title, xlabel="x (mm)")
axs[0].set_ylabel("Depth (mm)")
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to look at.** One plane wave is the blurriest and its cyst the greyest.
# Coherent compounding brings back the sharpness and darkens the cyst, close to the
# conventional image but from only 7 transmits instead of 33. The incoherent sum is
# smoother but not sharper.
#
# **Try this.** Change `ANGLES_DEG` (fewer or wider angles), or replace the plane
# waves by diverging waves (`"virtual_source_mm"` events, Learn 04).
#
# **Where next.** Learn 11 repeats a plane-wave image many times and reads the speed of
# moving scatterers from the phase change from image to image: Doppler.
