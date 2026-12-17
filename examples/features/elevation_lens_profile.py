"""Feature — A linear array with any elevation lens: a cubic profile.

A linear array focuses along x electronically (Learn 03), but along its height (the
elevation, y) the beam is set only by the shape of the element's face. Usually that
face carries a converging lens, so the image is a thin slice. A *diverging* lens does
the opposite: it spreads the beam in elevation, so one transmit insonifies a thick
volume instead of a slice. That is the idea behind the multilens probe (advanced study
`04_multilens`): a lens that widens each element's beam, for 3-D imaging with few
elements, or for a row-column or sparse probe whose elements must see a wide angle.

`ElevationProfileTransducer` is one element whose face is any curve z(y) along its
height; give the same curve to `LinearArrayTransducer(elevation_profile_mm=...)` and
every element of the array gets it. Here three arrays, identical except for that
curve:

- flat: no lens;
- converging: a circular lens, focus near 20 mm (`elevation_radius_mm`, its radius);
- cubic: z(y) = a·y² + b·y³, a degree-3 polynomial. Its y² term is a convex dome
  (diverging); its y³ term makes it lopsided, with a small dip near one rim, so the
  beam both widens and tilts.

You will see: the converging and the cubic array, then the elevation (YZ) beam of each array and
its directivity: strength against elevation angle.
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

from esdiva.emission import Emission
from esdiva.transducers import ElevationProfileTransducer, LinearArrayTransducer

pv.set_plot_theme("dark")  # Dark 3-D scenes, the style of every feature example.

FC_HZ = 3e6  # λ = 0.51 mm.
HEIGHT_MM = 6.0  # Element height: the elevation aperture.
A_PER_MM, B_PER_MM2 = -0.10, 0.03  # z = a·y² + b·y³ (mm): dome, then a lopsided dip.


def cubic_mm(y_mm):
    """Degree-3 face: convex centre (bulges toward the medium, +z), a dip near y = +2.2 mm."""
    return A_PER_MM * y_mm**2 + B_PER_MM2 * y_mm**3


# %% One element with the cubic face, tiled along its curved height
element = ElevationProfileTransducer(
    element_width_mm=0.25,
    element_height_mm=HEIGHT_MM,
    elevation_profile_mm=cubic_mm,
    no_sub_x=1,
    no_sub_y=24,  # Strips of equal arc length follow the curve.
    frequency_Hz=FC_HZ,
)
sag_mm = np.ptp(np.asarray(element.get_mesh().points)[:, 2])
print(f"One element: {element.get_mesh().n_cells} patches, {sag_mm:.2f} mm deep")

# %% Three arrays, same everything except the elevation face
common = {
    "n_elements": 32,
    "element_width_mm": 0.25,
    "element_height_mm": HEIGHT_MM,
    "kerf_mm": 0.05,
    "no_sub_x": 1,
    "no_sub_y": 24,
    "frequency_Hz": FC_HZ,
}
arrays = {
    "flat": LinearArrayTransducer(**common),
    "converging lens": LinearArrayTransducer(**common, elevation_radius_mm=20.0),
    "cubic lens": LinearArrayTransducer(**common, elevation_profile_mm=cubic_mm),
}

# %% The converging and the cubic array, side by side (depth +z points down)
plotter = pv.Plotter(shape=(1, 2), window_size=(1600, 700))
for k, name in enumerate(["converging lens", "cubic lens"]):
    plotter.subplot(0, k)
    plotter.add_mesh(arrays[name].get_mesh(), color="lightsteelblue", show_edges=True)
    plotter.add_text(name, font_size=12)
    plotter.show_grid(color="gray", xtitle="X (mm)", ytitle="Y (mm)", ztitle="Z (mm)")
    plotter.camera_position = [(14, -12, -9), (0, 0, 0), (0, 0, -1)]
plotter.show()

# %% Monochromatic elevation beam on the YZ plane through the array centre (Learn 02)
yz_plane = {"x_extent": [0, 0], "y_extent": [-30, 30], "z_extent": [2, 40],
            "dx": 0, "dy": 0.2, "dz": 0.2}  # fmt: skip
beams = {}
for name, array in arrays.items():
    p, coords = Emission(array, monochromatic=True)(yz_plane)
    beams[name] = np.abs(p[0])  # (Ny, Nz).
y, z = coords["y"], coords["z"]


# %% Elevation directivity: |P| on an arc 30 mm from the array centre, in the YZ plane
angles_deg = np.linspace(-60, 60, 241)
theta = np.deg2rad(angles_deg)
arc_mm = 30.0 * np.column_stack([np.zeros_like(theta), np.sin(theta), np.cos(theta)])
directivity_db = {}
for name, array in arrays.items():
    p_arc = np.abs(Emission(array, monochromatic=True)(arc_mm)[0]).ravel()
    directivity_db[name] = 20 * np.log10(p_arc / p_arc.max())
    above = angles_deg[directivity_db[name] >= -6]
    print(f"{name:16s} -6 dB from {above.min():+.0f} to {above.max():+.0f} deg")


# %% Plot: the three elevation beams, and their width against depth
fig, axes = plt.subplots(
    1, 4, figsize=(17, 4.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.3]}
)
for ax, (name, beam) in zip(axes, beams.items()):
    db = 20 * np.log10(beam / beam.max(axis=0, keepdims=True) + 1e-6)  # Per depth.
    ax.imshow(db.T, cmap="inferno", vmin=-30, vmax=0, aspect="auto",
              extent=[y[0], y[-1], z[-1], z[0]])  # fmt: skip
    ax.set(xlabel="y (mm)", title=name)
axes[0].set_ylabel("Depth z (mm)")
for name, curve in directivity_db.items():
    axes[3].plot(angles_deg, curve, label=name)
axes[3].set(xlabel="Elevation angle (deg)", ylabel="|P| (dB)", ylim=(-30, 1),
            title="Elevation directivity at 30 mm")  # fmt: skip
axes[3].legend()
fig.suptitle("Elevation beam (each depth normalised to its own peak, 30 dB)")
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to look at.** At 30 mm the flat and the converging faces send a narrow beam,
# -6 dB within ±3°. The cubic face sends something no symmetric lens can: a main beam
# tilted to about +5°, and on the other side a wide shoulder, from -10° to -50°, only
# 5 to 8 dB weaker. In a ray picture, that is the steep side of the face (toward -y,
# 1.7 mm deep) spreading its part of the wave over a wide range of angles.
#
# **Try this.** Set `B_PER_MM2 = 0` for a symmetric dome: the beam widens on both sides
# and stops tilting. Any shape works, e.g. `lambda y: -0.3 * np.abs(y)` (a roof) or a
# fitted profile.
#
# **Where next.** Advanced study `04_multilens` fits such a lens to a measured
# directivity and builds a whole matrix array from it; `custom_surface_element.py` does
# the same for round elements.
