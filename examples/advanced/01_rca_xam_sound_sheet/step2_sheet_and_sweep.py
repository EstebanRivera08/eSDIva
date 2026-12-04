"""
Step 2 — how thin is the xAM sheet, and how is it swept?

Maps are RMS over time (√⟨·²⟩): sampled above Nyquist, the time-integrated energy
is exact even when the peak of a 2f product falls between samples. The linear
TX1 map and the xAM map 2·p_L·p_R are compared off the bisector and across it.

Then the sheet is swept the way the paper does it, by sliding the sub-aperture.
The medium is homogeneous and the bars identical, so a slid aperture radiates the
same field translated: `Field.transform` moves the simulated sheet instead of
re-simulating it. One slide is re-simulated to check. Sheets fired at different
times add as POWER.

Run with:
    uv run examples/advanced/01_rca_xam_sound_sheet/step2_sheet_and_sweep.py
"""

# %% The xAM map and the linear map, RMS over time.
import matplotlib.pyplot as plt
import numpy as np
from step1_xam_sequence import (
    FIG_FOLDER,
    SAVE_FIG,
    emit,
    first,
    rca,
    three_pulses,
    x_mid,
    xwave,
)

from esdiva.utilities import to_dB

tx1, tx2, tx3 = three_pulses()
xam = tx1**2 - tx2**2 - tx3**2  # non-linear echo: 2·p_L·p_R survives

# RMS over time; the (Nx, 1, Nz) maps stay Fields on the same grid.
lin_map, xam_map = (np.sqrt((f**2).mean(axis=0)) for f in (tx1, xam))
x, z = lin_map.coords["x"], lin_map.coords["z"]

# %% How much is left off the sheet, and how wide is the sheet?
off = np.abs(x - x_mid) > 0.6  # outside the crossing zone at mid depth
iz = np.argmin(np.abs(z - 3.0))
lin_off, xam_off = (
    20 * np.log10(m.data[off, 0, iz].max() / m.data[:, 0, iz].max())
    for m in (lin_map, xam_map)
)


def width_6db(profile):
    """Width (mm) of the lobe around the bisector that stays above half its peak."""
    centre = np.argmin(np.abs(x - x_mid))
    above = profile >= profile[centre] / 2
    right = centre + np.argmin(above[centre:])
    left = centre - np.argmin(above[centre::-1])
    return x[right] - x[left]


depths = (z >= 2) & (z <= 6)
lin_w, xam_w = (
    [width_6db(m.data[:, 0, k]) for k in np.flatnonzero(depths)]
    for m in (lin_map, xam_map)
)
print(f"off the sheet at z = 3 mm: linear {lin_off:.1f} dB, xAM {xam_off:.1f} dB")
print(
    f"-6 dB width, z = 2-6 mm: linear {np.min(lin_w):.2f}-{np.max(lin_w):.2f} mm, "
    f"xAM {np.min(xam_w):.2f}-{np.max(xam_w):.2f} mm"
)


# %% Sweep the sheet by moving it, and check one move against a new simulation.
def shift_x(mm):
    T = np.eye(4)
    T[0, 3] = mm
    return T


slide = 8  # bars
d2, l2, r2 = xwave(first + slide)
p1, p2, p3 = (emit(d2, m) for m in (l2 | r2, l2, r2))
resimulated = np.sqrt(((p1**2 - p2**2 - p3**2) ** 2).mean(axis=0)).data
moved = xam_map.transform(shift_x(slide * rca.pitch_mm)).resample(xam_map).data
inside = np.abs(x - x_mid - slide * rca.pitch_mm) < 1.0  # away from the grid edges
gap = np.abs(moved - resimulated)[inside].max() / resimulated.max()
print(f"moved sheet vs re-simulated: largest difference {gap:.1e} of the peak")

# Sliding sweep, 4 bars per step. Sheets are fired apart, so they add as POWER.
sweep = sum(
    (xam_map**2).transform(shift_x(k * 4 * rca.pitch_mm)).resample(xam_map)
    for k in range(-3, 4)
)

# %% Figure.
ext = [x[0], x[-1], z[-1], z[0]]
panels = [
    ("Linear TX1, RMS |p| (dB)", to_dB(lin_map.data[:, 0, :])),
    ("xAM 2·p_L·p_R, RMS (dB)", to_dB(xam_map.data[:, 0, :])),
    ("xAM sheet swept, 7 positions (dB)", to_dB(sweep.data[:, 0, :]) / 2),
]
fig, axes = plt.subplots(1, 4, figsize=(17, 4.5), constrained_layout=True)
for ax, (title, img) in zip(axes, panels):
    im = ax.imshow(img.T, extent=ext, aspect="auto", cmap="inferno", vmin=-30, vmax=0)
    ax.set(title=title, xlabel="x (mm)", ylabel="z (mm)")
    fig.colorbar(im, ax=ax, shrink=0.8)
for m, label in ((lin_map, "linear TX1"), (xam_map, "xAM")):
    axes[3].plot(x, to_dB(m.data[:, 0, iz]), label=label)
axes[3].set(
    title="Lateral profile at z = 3 mm", xlabel="x (mm)", ylabel="dB", ylim=(-40, 1)
)
axes[3].legend()
axes[3].grid(alpha=0.3)

if SAVE_FIG:
    FIG_FOLDER.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_FOLDER / "step2_sheet_and_sweep.png", dpi=150)
else:
    plt.show()
