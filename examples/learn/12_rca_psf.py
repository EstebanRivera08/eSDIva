"""Learn 12 — PSF of a row-column (RCA) probe: a 3-D image from 2·N wires.

So far the arrays were linear: they focus in x, and only a fixed lens (or nothing)
focuses in elevation y. To focus in both x and y and image in 3-D, one would need a
full matrix of N × N elements, so N² cables: 1024 for a small 32 × 32 probe.

A row-column addressed (RCA) probe keeps only 2·N. It has N long bars ("columns",
lying along y) on top of N bars at 90° ("rows", lying along x). Each set is just a
linear array. When the columns send plane waves steered in x and the rows listen:

- along **y**, the rows focus on receive with DAS, as in Learn 09;
- along **x**, each row is long, so there is no receive focus: the focus comes only
  from compounding the steered plane waves, as in Learn 10.

The delay-and-sum delay of a voxel (x, y, z), for the plane wave at angle θ and the
receiving row i at position r_i, is (Flesch et al., 2017)

    τ = [z·cos θ + x·sin θ] / c  +  sqrt(z² + (y − r_i)²) / c

The first term (transmit) depends on x but not on y; the second (receive) on y but not
on x: each direction is focused by a different half of the system.

Close to the probe, a few steered angles make a narrower synthetic aperture than the
receiving rows, so the spot is longer along x than along y. Swap the roles (rows send,
columns listen) and it is longer along y. Adding the two complex images is "Orthogonal
Plane Wave" compounding (OPW, Flesch et al., 2017): both halves add up in phase at the
point, and the spot becomes round.

You will see: the probe (columns red, rows blue), then the 3-D PSF of one point for
each half and for their OPW sum, as see-through volumes from 0 to -25 dB.

Docs: https://estebanrivera08.github.io/eSDIva/user-guide/reception/
"""

# %% Imports
import numpy as np
import pyvista as pv

from esdiva.beamforming import RF2IQ, das_rca_volume
from esdiva.reception import Reception
from esdiva.transducers import RowColumnAddressedTransducer
from esdiva.utilities import tone_burst

FC_HZ = 5e6
FS = 100e6
C = 1540.0
POINT_MM = [0.0, 0.0, 14.0]  # 1.5 × the 9.6 mm aperture, as in Flesch et al.
ANGLES_DEG = np.linspace(-8, 8, 17)  # 17 plane waves, 1° apart, per orientation.

# %% RCA probe: 32 columns crossed with 32 rows (64 channels instead of 1024)
# As in Flesch et al. (2017): a 32 + 32 RCA at 5 MHz with a 300 µm pitch.
rca = RowColumnAddressedTransducer(
    n_elements=32,
    element_width_mm=0.28,
    kerf_mm=0.02,
    no_sub_x=1,
    no_sub_y=16,  # A bar is long: many patches along it.
    frequency_Hz=FC_HZ,
)
for probe in (rca.columns, rca.rows):
    probe.impulse_response = tone_burst(FC_HZ, n_cycles=2, fs=FS)

rca.show(kwargs_columns={"color": "red"}, kwargs_rows={"color": "blue"})

# %% Two acquisitions of one point: columns send / rows listen, then the reverse
grid = {"x_extent": [-4, 4], "y_extent": [-4, 4], "z_extent": [12.5, 15.5],
        "dx": 0.05, "dy": 0.05, "dz": 0.03}  # fmt: skip


def acquire(tx, rx):
    """Complex PSF volume (I + jQ) of one point, for plane waves sent by `tx`."""
    rx.delays[:] = 0  # Listening bars record raw echoes: no delay of their own.
    events = []
    for angle in ANGLES_DEG:
        # Each array steers along its own axis: x for the columns, y for the rows.
        tx.compute_delays(angle_steering_deg=float(angle))
        events.append({"delays": tx.delays.copy(), "apodization": np.ones(32)})
    sim = Reception(tx, rx, c=C, fs=FS, excitation=tone_burst(FC_HZ, 2, fs=FS))
    rf, coords = sim.sequence_rf(np.array([POINT_MM]), np.ones(1), events)
    kw = {
        "coords": coords,
        "angles_deg": ANGLES_DEG,
        "tx_centers_mm": tx.element_centers * 1e3,
        "rx_centers_mm": rx.element_centers * 1e3,
        "rx_length_mm": rca.bar_length_mm,
        "grid_mm": grid,
        "c": C,
        "fnum": 1.5,  # Hann receive apodization (the default) with F# = 1.5.
    }
    volume, axes = das_rca_volume(rf, **kw)  # RF along depth (Learn 09).
    z_m = axes["z_mm"] * 1e-3
    fs_depth = C / (2 * (z_m[1] - z_m[0]))  # One depth step = a round trip of 2·dz/c.
    # Learn 06; a short filter because the volume is only 100 samples deep.
    iq = RF2IQ(volume, fs_depth, FC_HZ, t0=2 * z_m[0] / C, numtaps=31)
    return iq, axes


cols_rows, axes = acquire(rca.columns, rca.rows)  # Side lobes along x.
rows_cols, _ = acquire(rca.rows, rca.columns)  # Side lobes along y.
opw = cols_rows + rows_cols  # Same time reference: the two add coherently.


# %% Measure the -6 dB and -20 dB widths across x and y, through the peak
def width(profile, axis_mm, db):
    above = axis_mm[profile >= profile.max() * 10 ** (db / 20)]
    return above.max() - above.min()


x, y, z = axes["x_mm"], axes["y_mm"], axes["z_mm"]
volumes = {
    "columns send, rows listen\nlong along x": np.abs(cols_rows),
    "rows send, columns listen\nlong along y": np.abs(rows_cols),
    "OPW: sum of both\nround": np.abs(opw),
}
for name, env in volumes.items():
    ix, iy, iz = np.unravel_index(np.argmax(env), env.shape)
    for db in (-3, -6):
        wx, wy = width(env[:, iy, iz], x, db), width(env[ix, :, iz], y, db)
        print(f"{name.splitlines()[0]:22s} {db} dB width: x {wx:.2f}, y {wy:.2f} mm")

# %% 3-D PSFs side by side, drawn as see-through volumes (0 to -25 dB)
plotter = pv.Plotter(shape=(1, 3), window_size=(1500, 550))
for k, (name, env) in enumerate(volumes.items()):
    plotter.subplot(0, k)
    image = pv.ImageData(
        dimensions=env.shape, spacing=(x[1] - x[0], y[1] - y[0], z[1] - z[0]),
        origin=(x[0], y[0], z[0]),
    )  # fmt: skip
    image["dB"] = np.maximum(20 * np.log10(env / env.max() + 1e-12), -25).ravel(
        order="F"
    )
    # Linear opacity: -25 dB is invisible, 0 dB is opaque.
    plotter.add_volume(image, scalars="dB", cmap="jet", clim=(-25, 0),
                       opacity="linear", mapper="smart", show_scalar_bar=k == 2)  # fmt: skip
    plotter.add_text(name, font_size=11)
    plotter.add_axes(xlabel="x", ylabel="y", zlabel="z")
    # Seen from the probe side, slightly tilted, like the figure of Flesch et al.
    plotter.camera_position = [(0.6, 1.0, 1.0), (0, 0, 14), (0, -1, 0)]
plotter.show()

# %% [markdown]
# **What to look at.** With the columns sending, the spot is longer along
# x than along y (the printed -6 dB widths: 1.4 mm vs 1.0 mm); with the rows sending it is
# the other way round. Their OPW sum is round (1.2 mm both ways), with a faint star.
#
# **A detail you may notice.** A weaker copy (about -10 dB) sits 0.4 mm below the
# point. It is the echo reaching the *ends* of the long bars: from the point to a bar
# end the path is longer by sqrt(z² + (L/2)²) - z, which in depth is 0.40 mm here
# (z = 14 mm, bar length L = 9.6 mm). Moving the point to 10 or 20 mm moves the copy to
# 0.54 and 0.30 mm, as this formula predicts: it is an edge effect of RCA bars.
#
# **Try this.** Move the point deeper (20 mm): the halves become rounder. Use one
# plane wave (`ANGLES_DEG = np.array([0.0])`): each half becomes
# a long line, and their OPW sum a sharp spot with a cross-shaped tail. Add the two
# envelopes (`np.abs(cols_rows) + np.abs(rows_cols)`) instead of the complex images and
# compare.
#
# **Where next.** Advanced study `01_rca_xam_sound_sheet` uses an RCA to send thin
# "sound sheets". Learn 13 records every transmit-receive pair: full matrix capture.
