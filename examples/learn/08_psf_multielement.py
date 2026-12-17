"""Learn 08 — PSF of an array: an image built line by line.

In Learn 07 the PSF came from one element, whose focus is fixed by its shape. An
imaging array is different: each element can fire with its own delay (phase) and its
own amplitude (apodization), so there are many ways to send and receive waves, and the
PSF depends not only on the array geometry but also on that choice: the *sequence*.

Here we use a linear array of 128 elements and the easiest, conventional approach. For
each line of the image, the array sends one beam focused at a chosen depth, then
receives with the same focus, which undoes the delays so the echoes from that line add
up in phase (Learn 03 shows what such a focused beam looks like). The array does the
focusing itself, on transmit and on receive, so the summed signal already is the
image line: no beamforming has to be computed afterwards.
Step sideways, repeat, and the lines make the image.

We image five point scatterers on the axis, at different depths, to see how a point
looks with this approach. With one fixed focus, points are sharpest at the focal depth and
blur above and below it (the depth of field). Both foci are fixed at that depth,
so far from it the points smear out sideways.

You will see: the image (60 dB range) of the point targets, with the focal depth marked.

Docs: https://estebanrivera08.github.io/eSDIva/user-guide/reception/
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import hilbert

from esdiva.reception import Reception
from esdiva.transducers import LinearArrayTransducer
from esdiva.utilities import tone_burst

FC_HZ = 3e6
FS = 100e6
C = 1540.0
FOCUS_DEPTH_MM = 60.0

# %% Array; the 2-cycle pulse models the piezo response on transmit and receive
tx = LinearArrayTransducer(
    n_elements=128,
    element_width_mm=0.41,
    element_height_mm=5.0,
    kerf_mm=0.1,
    no_sub_x=1,
    no_sub_y=4,
    frequency_Hz=FC_HZ,
)
tx.impulse_response = tone_burst(FC_HZ, n_cycles=2, fs=FS)
rx = tx.copy()
sim = Reception(tx, rx, c=C, fs=FS, excitation=tone_burst(FC_HZ, n_cycles=2, fs=FS))

# Five point targets on the axis, every 20 mm from 20 to 100 mm deep.
z_targets = np.arange(20, 101, 20.0)
targets_mm = np.column_stack(
    [np.zeros_like(z_targets), np.zeros_like(z_targets), z_targets]
)

# %% [markdown]
# `scan_focusline` makes one full image line: focus on transmit and receive at the
# given point and sum the channels into one RF line; its envelope is one image
# column. Looping over x builds the image.

# %% Scan: one focused line every 0.5 mm
x_lines_mm = np.arange(-8, 8.01, 0.5)
depth_mm = np.arange(10, 110, 0.05)  # Common depth axis for all lines.
image = []
for x in x_lines_mm:
    line, coords = sim.scan_focusline(
        [x, 0, FOCUS_DEPTH_MM], targets_mm, FoverD=2.0, apodization_type="hanning"
    )
    envelope = np.abs(hilbert(line))  # The line's envelope (Learn 06).
    t = coords["t0"] + np.arange(envelope.size) * coords["dt"]
    # Round trip: the echo from depth z arrives at t = 2z/c, so z = c·t/2 (in mm).
    image.append(np.interp(depth_mm, t * C / 2 * 1e3, envelope))
image = np.array(image).T  # Shape (depth, lines).

# %% Display in dB
floor = 1e-3  # -60 dB: darker pixels are clipped to black.
bmode_db = 20 * np.log10(np.maximum(image / image.max(), floor))
plt.figure(figsize=(4, 8))
plt.imshow(
    bmode_db,
    cmap="gray",
    aspect="equal",
    extent=[x_lines_mm[0], x_lines_mm[-1], depth_mm[-1], depth_mm[0]],
)
plt.axhline(FOCUS_DEPTH_MM, color="r", ls="--", lw=0.8, label="focal depth")
plt.xlabel("x (mm)")
plt.ylabel("Depth (mm)")
plt.title("Focused lines: PSF at each depth")
plt.colorbar(label="dB")
plt.legend(loc="lower right")
plt.show()

# %% [markdown]
# **Try this.**
#
# - The apodization weights the elements across the aperture. Here we used
#   `"hanning"`, which lowers the side lobes of the PSF but widens its main lobe a
#   little. `scan_focusline` also knows `"rect"` (all elements equal) and `"hamming"`:
#   change `apodization_type` and compare the side lobes.
# - Move `FOCUS_DEPTH_MM` and watch the sharpest point follow it.
# - Change `FoverD`: a smaller F-number means a wider aperture and a narrower focus,
#   but a shorter depth of field.
#
# **Where next.** Focusing every line takes one transmit per line. Learn 09 sends one
# unfocused wave for the whole image and does the focusing afterwards in software.
