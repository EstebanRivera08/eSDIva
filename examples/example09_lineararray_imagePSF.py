"""
Example 09: Linear Array — B-mode PSF Image via DAS Beamforming

Field II parallel: ``fieldiiexamples/linear_psf_example/`` (sesr.m scenario)

Simulates a PSF phantom (20 on-axis point scatterers at 5 mm intervals,
z = 15–110 mm), acquires RF data with ``ReceptionSDI.rf_sequence``,
and beamforms with ``pyfield.beamforming.das`` to produce a
log-compressed B-mode image.

  1. PSF phantom: 20 on-axis scatterers, z = 15, 20, …, 110 mm
  2. 128-element linear array, 3 MHz, λ-pitch, Hanning-windowed IR on TX and RX
  3. Multi-focus TX sequence: 20 scan lines, fixed focus at z = 60 mm
  4. Sliding 64-element active aperture per scan line
  5. rf_seq shape: (N_lines, Nt, E_rx)
  6. DAS receive focus at (x_line, 0, 60 mm) → RF line, inactive channels zeroed
  7. Hilbert envelope + global log-compression → B-mode image

Field II difference: Field II performs TX + RX beamforming inside
``calc_scat``.  PyField separates simulation and beamforming —
``pyfield.beamforming.das`` applies receive delays and sums channels.

Run with:
    uv run examples/example09_lineararray_imagePSF.py
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
from config import FIG_FOLDER, SAVE_FIG
from scipy.signal import hilbert

from pyfield.beamforming import DAS_focused_scanline as das
from pyfield.reception import Reception, ReceptionSDI
from pyfield.transducers import LinearArrayTransducer

# ============================================================================
# CONFIGURATION  (matches fieldiiexamples/linear_psf_example/field.m)
# ============================================================================
C = 1540.0  # speed of sound (m/s)
FS = 100e6  # sampling frequency (Hz)
F0 = 3e6  # centre frequency (Hz)
PULSE_CYCLES = 2
SAVE_FIG = True
FOVERD = 2
APOD_TYPE = "hanning"

N_ELEMENTS = 128  # total physical elements
N_ACTIVE = 64  # active aperture per scan line

LAMBDA = C / F0  # wavelength (m)
ELEMENT_WIDTH_MM = LAMBDA * 1e3  # ≈ 0.513 mm (λ-pitch element width)
ELEMENT_HEIGHT_MM = 5.0  # mm
KERF_MM = 0.1  # mm
PITCH_MM = ELEMENT_WIDTH_MM + KERF_MM

Z_FOCUS_MM = 60.0  # fixed TX/RX focal depth (mm)

# Scan-line grid: 20 lines over ±10 mm (matches field.m no_lines/image_width)
NO_LINES = 20
IMAGE_WIDTH_MM = 20.0
X_LINES_MM = np.linspace(-IMAGE_WIDTH_MM / 2, IMAGE_WIDTH_MM / 2, NO_LINES)

# PSF phantom: 20 on-axis scatterers at z = 15, 20, …, 110 mm (pts_pha.m)
N_SCAT = 20
SCATTERER_POS = np.column_stack(
    [
        np.zeros(N_SCAT),
        np.zeros(N_SCAT),
        (np.arange(1, N_SCAT + 1) * 5.0 + 10.0),  # z = 15…110 mm
    ]
).astype(np.float32)
SCATTERER_AMP = np.ones(N_SCAT, dtype=np.float32)

print("\n--- Example 09: Linear Array — B-mode PSF Image ---\n")
print("Field II parallel: linear_psf_example/sesr.m")
print(
    f"Phantom: {N_SCAT} on-axis scatterers, z = {SCATTERER_POS[:, 2].min():.0f}–"
    f"{SCATTERER_POS[:, 2].max():.0f} mm"
)
print(f"Scan lines: {NO_LINES}, focus at z = {Z_FOCUS_MM} mm")

if SAVE_FIG:
    FIG_FOLDER.mkdir(exist_ok=True)

# ============================================================================
# STEP 1: LINEAR ARRAY (128 elements, λ-pitch, 3 MHz)
# ============================================================================
tx = LinearArrayTransducer(
    n_elements=N_ELEMENTS,
    element_width_mm=ELEMENT_WIDTH_MM,
    element_height_mm=ELEMENT_HEIGHT_MM,
    kerf_mm=KERF_MM,
    no_sub_x=1,
    no_sub_y=4,
    frequency_Hz=F0,
)
rx = tx.copy()

# 2-cycle Hanning-windowed pulse — used as IR for TX and RX, and as TX excitation
t_pulse = np.arange(0, PULSE_CYCLES / F0, 1.0 / FS)
pulse = (np.sin(2 * np.pi * F0 * t_pulse) * np.hanning(len(t_pulse))).astype(np.float32)

tx.impulse_response = pulse
rx.impulse_response = pulse
excitation = pulse.copy()

# ============================================================================
# STEP 2: BUILD TX EVENTS — sliding N_ACTIVE aperture, focus at z=60 mm
# ============================================================================
# Sliding aperture formula from sesr.m:
#   N_pre = round(x / (width+kerf) + N_elements/2 - N_active/2)
tx_events = []
apod_per_line = []

for x in X_LINES_MM:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        focus = [x, 0, Z_FOCUS_MM]
        delays = tx.compute_delays(focus_mm=focus, inline=False)
        apods = tx.compute_apodization(
            focus_mm=focus,
            FoverD=FOVERD,
            apodization_type=APOD_TYPE,
            inline=False,
        )

    tx_events.append({"delays": delays, "apodization": apods})
    apod_per_line.append(apods)

# ============================================================================
# STEP 3: ACQUIRE RF DATA  → (N_lines, Nt, E_rx)
# ============================================================================
sim = ReceptionSDI(tx, rx, c=C, fs=FS, excitation=excitation)
rf_seq, coords = sim.rf_sequence(SCATTERER_POS, SCATTERER_AMP, tx_events)
# rf_seq.shape = (N_seq, Nt, E_rx)

print(f"\nRF sequence shape: {rf_seq.shape}  (N_lines, Nt, E_rx)")

# ============================================================================
# STEP 4: DAS BEAMFORMING + GLOBAL LOG-COMPRESSION
# ============================================================================
# TX focus time-reference correction.
#
# PyField references focusing delays to the FARTHEST element
# (``delays = dist.max() - dist``), so the beam-axis element carries a bulk
# delay ``max(delays) = (dist.max() - z_focus)/c``.  That bulk delay pushes the
# emission late, placing every echo ~``(dist.max() - z_focus)/2`` too deep.
# Field II avoids this by referencing delays to the beam axis
# (``xdc_center_focus``).  We reproduce that reference here by subtracting each
# line's beam-axis delay from its time origin.  Because ``dist.max()`` grows for
# off-centre lines, this correction is PER LINE — using a single shared origin
# would curve and smear the off-axis PSF.  The residual ~0.5 mm bias is the
# excitation⊛IR group delay, which Field II's RF carries too.
common_depth_mm = np.arange(9.0, 120.0 + 0.05, 0.05)  # shared display axis
env_lines = []
for i, x in enumerate(X_LINES_MM):
    rf_active = rf_seq[i].copy()  # (Nt, E_rx)
    rf_active[:, apod_per_line[i] == 0] = 0.0  # mask inactive channels
    rf_line = das(rf_active, coords, rx, focus_mm=[float(x), 0.0, Z_FOCUS_MM], c=C)

    bulk_delay = float(tx_events[i]["delays"].max())  # beam-axis TX delay
    t_line = (coords["t0"] - bulk_delay) + np.arange(len(rf_line)) * coords["dt"]
    depth_line_mm = t_line * C / 2 * 1e3

    env_line = np.abs(hilbert(rf_line.astype(np.float64)))
    env_lines.append(
        np.interp(common_depth_mm, depth_line_mm, env_line, left=0, right=0)
    )

# Global Hilbert envelope + log-compression (60 dB dynamic range, like mk_img.m)
env_matrix = np.stack(env_lines, axis=1)  # (N_depth, N_lines)
global_max = env_matrix.max()
bmode = 20.0 * np.log10(np.maximum(env_matrix / global_max, 10 ** (-60 / 20)))

# ============================================================================
# STEP 5: DISPLAY B-MODE IMAGE (depth 9–120 mm, matching mk_img.m axis limits)
# ============================================================================
fig, ax = plt.subplots(figsize=(4, 10))
im = ax.imshow(
    bmode,
    aspect="equal",
    extent=[X_LINES_MM[0], X_LINES_MM[-1], common_depth_mm[-1], common_depth_mm[0]],
    cmap="gray",
    vmin=-60,
    vmax=0,
)
plt.colorbar(im, ax=ax, label="dB")
ax.set_xlabel("Lateral (mm)")
ax.set_ylabel("Depth (mm)")
ax.set_title(
    "B-mode PSF image (mask) \n"
    f"DAS focus at z={Z_FOCUS_MM} mm\n"
    f"{NO_LINES} lines × {N_ACTIVE}/{N_ELEMENTS} act. elems.\n"
    f"3 MHz with apod = '{APOD_TYPE}'"
)

# Mark true scatterer positions
for s in SCATTERER_POS:
    if common_depth_mm[0] <= s[2] <= common_depth_mm[-1]:
        ax.plot(s[0], s[2], "r+", markersize=8, markeredgewidth=1.5)

plt.tight_layout()

if SAVE_FIG:
    figname = f"bmode_psf_FD{FOVERD}_{APOD_TYPE}.png"
    plt.savefig(str(FIG_FOLDER / figname), dpi=150)
    print(f"\nSaved to {FIG_FOLDER / figname}")

plt.show()
