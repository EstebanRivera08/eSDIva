"""Feature — Quiet the ends of row-column bars: roll-off apodization.

A row-column (RCA) probe sends and listens with long bars that run across the whole
aperture. Their abrupt ends send and hear their own edge waves: from a point at depth z
the path to a bar end is longer by sqrt(z² + (L/2)²) − z, so a weaker copy of every
echo appears below it (Learn 12 shows it at about −10 dB, 0.4 mm below a point at
14 mm). Real RCA probes soften the ends by making the face less sensitive towards
them, the "roll-off" or integrated apodization of Rasmussen et al. (IEEE TUFFC 62(5),
2015). It is fixed by construction, unlike the channel apodization the scanner sets.

In eSDIva this is `patch_apodization`: a weight for every patch of an element's face.
Given as a function `w(x_mm, y_mm)` of each patch's offset from its element centre, in
the array's own frame (y runs along the bar for both `.columns` and `.rows`), it fits
any bar length and follows the probe when it moves. The simulators multiply each
patch by it; the beamformer needs nothing.

You will see: the weight along a bar, and the point spread along depth through the
point for flat bars and for bars whose outer 20 % at each end are tapered.
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np

from esdiva.beamforming import DAS, RF2IQ
from esdiva.reception import Reception
from esdiva.transducers import RowColumnAddressedTransducer
from esdiva.utilities import tone_burst

FC_HZ, FS, C = 5e6, 100e6, 1540.0
POINT_MM = [0.0, 0.0, 14.0]
ANGLES_DEG = np.linspace(-8, 8, 9)  # Plane waves sent by the columns.
RAMP = 0.2  # Fraction of the bar length tapered at each end.
grid = {"x_extent": [-3, 3], "y_extent": [-3, 3], "z_extent": [13, 15.5],
        "dx": 0.05, "dy": 0.05, "dz": 0.03}  # fmt: skip


def roll_off(bar_length_mm):
    """Weight w(x, y): 1 in the middle of the bar, a half-cosine to 0 at its ends."""

    def w(x_mm, y_mm):
        u = np.clip((bar_length_mm / 2 - np.abs(y_mm)) / (RAMP * bar_length_mm), 0, 1)
        return 0.5 - 0.5 * np.cos(np.pi * u)

    return w


def point_spread(tapered):
    """Complex PSF volume of one point: columns send plane waves, rows listen."""
    rca = RowColumnAddressedTransducer(
        n_elements=32, element_width_mm=0.28, kerf_mm=0.02, frequency_Hz=FC_HZ
    )
    for bars in (rca.columns, rca.rows):
        bars.impulse_response = tone_burst(FC_HZ, n_cycles=2, fs=FS)
        if tapered:
            bars.patch_apodization = roll_off(rca.bar_length_mm)
    tx, rx = rca.columns, rca.rows
    rx.delays[:] = 0
    events = []
    for angle in ANGLES_DEG:
        tx.compute_delays(angle_steering_deg=float(angle))
        events.append({"delays": tx.delays.copy(), "apodization": np.ones(32)})
    sim = Reception(tx, rx, c=C, fs=FS, excitation=tone_burst(FC_HZ, 2, fs=FS))
    rf, coords = sim.sequence_rf(np.array([POINT_MM]), np.ones(1), events)
    iq, coords_iq = RF2IQ(rf, coords, FC_HZ)
    image, axes = DAS(iq, coords_iq, tx, rx, grid, events, c=C, fnum=1.5)
    return np.abs(image), axes, rca


# %% Flat bars, then bars with roll-off ends
volumes = {}
for label, tapered in (("flat bars", False), (f"roll-off ({RAMP:.0%} each end)", True)):
    volumes[label], axes, rca = point_spread(tapered)
x, y, z = axes["x_mm"], axes["y_mm"], axes["z_mm"]
ix, iy = np.argmin(abs(x)), np.argmin(abs(y))
ghost_z = np.hypot(POINT_MM[2], rca.bar_length_mm / 2) - POINT_MM[2]  # Path excess.
print(f"bar-end copy expected {ghost_z / 2:.2f} mm below the point (half the excess)")
for label, v in volumes.items():
    depth = 20 * np.log10(v[ix, iy] / v.max())
    k0 = np.argmax(depth)
    k1 = np.argmin(abs(z - z[k0] - ghost_z / 2))
    iz = np.unravel_index(np.argmax(v), v.shape)[2]
    w_x = np.ptp(x[v[:, iy, iz] >= 0.5 * v.max()])
    w_y = np.ptp(y[v[ix, :, iz] >= 0.5 * v.max()])
    print(f"{label:24s} copy {depth[k1 - 3 : k1 + 4].max():6.1f} dB | "
          f"-6 dB width x {w_x:.2f}, y {w_y:.2f} mm")  # fmt: skip

# %% Plot: the weight along a bar, and the depth profile through the point
fig, (ax_w, ax_z) = plt.subplots(1, 2, figsize=(11, 4))
along = np.linspace(-rca.bar_length_mm / 2, rca.bar_length_mm / 2, 400)
ax_w.plot(along, np.ones_like(along), color="tab:gray", label="flat bars")
ax_w.plot(along, roll_off(rca.bar_length_mm)(0 * along, along), color="tab:green",
          label=f"roll-off ({RAMP:.0%} each end)")  # fmt: skip
ax_w.set(xlabel="Position along the bar (mm)", ylabel="Patch weight",
         title="Sensitivity along one bar", ylim=(-0.05, 1.1))  # fmt: skip
ax_w.legend(fontsize=8)
for (label, v), color in zip(volumes.items(), ("tab:gray", "tab:green")):
    ax_z.plot(z, 20 * np.log10(v[ix, iy] / v.max()), color=color, label=label)
ax_z.axvline(POINT_MM[2] + ghost_z / 2, color="k", lw=0.6, ls=":")
ax_z.annotate("bar-end copy", (POINT_MM[2] + ghost_z / 2, -6), xytext=(6, 0),
              textcoords="offset points", fontsize=8)  # fmt: skip
ax_z.set(xlabel="Depth z (mm)", ylabel="Envelope (dB)", ylim=(-50, 1),
         title="Through the point, along depth")  # fmt: skip
ax_z.legend(fontsize=8)
fig.suptitle("Row-column probe: tapering the bar ends removes their echo copy")
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to look at.** With flat bars a copy of the point sits about 0.4 mm below it,
# at about −10 dB: the echo heard by the bar ends. Tapering the outer 20 % of every bar
# lowers it to about −26 dB, while the −6 dB spot (1.3 × 1.0 mm) and the peak stay the
# same: the ends contribute little to the focus and most of the copy.
#
# **Try this.** Set `RAMP = 0.3`: the copy drops further (about −34 dB) and the spot
# starts to widen along y (the receiving rows are effectively shorter). Move the point
# to 20 mm: the copy moves closer to it, as the path formula predicts.
#
# **Where next.** Learn 12 builds the full 3-D PSF of this probe; `patch_apodization`
# also shades an elevation or switches off a ring of any transducer.
