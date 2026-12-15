"""Application — Any curved element: an aspheric cap, and how to tile it.

`RadialProfileTransducer` builds an element from any axisymmetric surface height
z(r). Here a diverging cap like one lens of a multilens array (advanced study
`04_multilens`): a convex dome, 1.5 mm high over a 10 mm diameter (3 wavelengths at
3 MHz), with a small dimple at its centre. Like every eSDIva aperture (Learn 01) it is
tiled into small flat patches, and each patch must be small for the SIR formula to
hold at the field points: width w << sqrt(4·l·c/f) at distance l.

Two ways to tile the same surface, with the same `no_sub_diameter`:

- `method="radial"`: concentric rings, each cut into patches. The rim is exactly
  circular and every patch follows the slope of the surface.
- `method="cartesian"`: a square (x, y) grid lifted onto the surface. Fine for a flat
  or mildly curved piston; on a steep cap the patches near the rim are sheared.

You will see: both meshes, then the surface profile, the directivity of each tiling
against a very fine reference, and the error of each against its number of patches.
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

from esdiva.emission import Emission
from esdiva.transducers import RadialProfileTransducer

pv.set_plot_theme("dark")  # Dark 3-D scenes, the style of every application.

FC_HZ = 3e6
DIAMETER_MM = 10.0
N_SUB = 16  # Patches across the diameter, for both tilings.


def cap_sag_mm(r_mm):
    """Convex dome (1.5 mm high) with a 0.2 mm dimple at its centre."""
    return -1.5 * (r_mm / (DIAMETER_MM / 2)) ** 2 + 0.2 * np.exp(-((r_mm / 1.2) ** 2))


def make_cap(method, n_sub):
    return RadialProfileTransducer(
        diameter_mm=DIAMETER_MM,
        surface_sag_mm=cap_sag_mm,
        no_sub_diameter=n_sub,
        method=method,
        frequency_Hz=FC_HZ,
    )


caps = {
    "radial": make_cap("radial", N_SUB),
    "cartesian": make_cap("cartesian", N_SUB),
    "reference (radial, 80)": make_cap("radial", 80),
}

# %% The two tilings of the same surface, side by side
plotter = pv.Plotter(shape=(1, 2), window_size=(1600, 700))
for k, name in enumerate(["radial", "cartesian"]):
    plotter.subplot(0, k)
    plotter.add_mesh(
        caps[name].get_mesh(),
        color="lightsteelblue",
        show_edges=True,
        edge_color="#333333",
    )
    plotter.add_text(f'method="{name}", {N_SUB} across', font_size=11)
    plotter.camera_position = [(14, -14, 10), (0, 0, -0.8), (0, 0, 1)]
plotter.show()

# %% Directivity: |P| on an arc 30 mm from the centre (monochromatic, Learn 02)
angles_deg = np.linspace(-70, 70, 141)
theta = np.deg2rad(angles_deg)
arc_mm = 30.0 * np.column_stack([np.sin(theta), np.zeros_like(theta), np.cos(theta)])


def directivity_db(cap):
    p = np.abs(Emission(cap, monochromatic=True)(arc_mm)[0]).ravel()
    return 20 * np.log10(p / p.max())


reference = directivity_db(caps["reference (radial, 80)"])

# %% Accuracy against the number of patches, for both tilings
convergence = {}
for method in ["radial", "cartesian"]:
    points = []
    for n_sub in [8, 12, 16, 24, 32, 48]:
        cap = make_cap(method, n_sub)
        error = np.abs(directivity_db(cap) - reference)[reference > -20].max()
        points.append((cap.get_mesh().n_cells, error))
        print(f"{method:9s} no_sub_diameter={n_sub:2d}: {points[-1][0]:5d} patches, "
              f"max error above -20 dB = {error:.2f} dB")  # fmt: skip
    convergence[method] = np.array(points)

# %% Plot: profile, directivity, convergence
r_mm = np.linspace(0, DIAMETER_MM / 2, 200)
fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(17, 4.5))
ax0.plot(r_mm, cap_sag_mm(r_mm) * 1e3, "k")
ax0.set(xlabel="r (mm)", ylabel="z (µm)", title="Surface profile z(r)")
ax1.plot(angles_deg, reference, "k:", label="reference (radial, 80 across)")
ax1.plot(angles_deg, directivity_db(caps["radial"]), "C0-", label=f"radial, {N_SUB}")
ax1.plot(
    angles_deg, directivity_db(caps["cartesian"]), "C3--", label=f"cartesian, {N_SUB}"
)
ax1.set(xlabel="Angle (deg)", ylabel="|P| (dB)", title="Directivity at 30 mm",
        ylim=(-30, 1))  # fmt: skip
ax1.legend(fontsize=8)
for method, color in (("radial", "C0"), ("cartesian", "C3")):
    n, err = convergence[method].T
    ax2.plot(n, err, "o-", color=color, label=method)
ax2.set(xscale="log", xlabel="Number of patches", ylabel="Max error (dB)",
        title="Error vs reference, above -20 dB")  # fmt: skip
ax2.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to look at.** The cap spreads the beam over about ±40°, as a diverging lens
# should. At the same `no_sub_diameter` the cartesian grid has more patches (it
# refines near the rim), so compare at the same number of patches (right panel): the
# radial tiling reaches 0.3 dB with about 1 000 patches, while the cartesian one
# levels off above 1.5 dB even with 8 000 patches. For a curved element, use
# `method="radial"`.
#
# **Try this.** Set the dome height to 0.2 mm (a nearly flat piston) and rerun: the
# two tilings come much closer.
#
# **Where next.** Advanced study `04_multilens` fits such a cap to a measured lens
# directivity and builds a whole matrix array from it.
