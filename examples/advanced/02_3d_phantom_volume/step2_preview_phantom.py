"""Step 2 — look at the phantom and the acquisition BEFORE spending simulation time.

1. Truth slices: the echogenicity map at y = 0 (tubes and wires), at the sphere's
   elevation, and a C-plane at the cyst depth.
2. Setup in 3-D: the probe, the virtual sources behind it and the scatterer cloud,
   each scatterer as bright as its echo. Dark targets show as holes, bright ones as
   dense clusters.
3. Shapes in 3-D: the true targets as solids (blue = anechoic, gold = x4 brighter,
   red = the thin wires).

Run with:
    uv run examples/advanced/02_3d_phantom_volume/step2_preview_phantom.py
"""

# %% Setup.
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).parents[1]))  # advanced/, for config.py.
sys.path.insert(0, str(Path(__file__).parent))
from config import SAVE_FIG
from helpers import (
    colorbar_args,
    ECHO_CMAP,
    add_box,
    add_probe,
    add_virtual_sources,
    dark_scene,
    frame,
)
from step1_define_phantom_TX_RX import FIG_DIR, SC, SCENARIO, build_phantom, phantom_map

FIG_DIR.mkdir(parents=True, exist_ok=True)
VOLUME = SC["volume"]
DB_RANGE = 25  # scatterers more than 25 dB under the brightest are not drawn
(sx, sy, sz), sr, _ = SC["spheres"][0]
probe = SC["make_probe"](SC["fc"])
centre = np.array([np.mean(VOLUME[k]) for k in ("x_extent", "y_extent", "z_extent")])
focus = centre * [1, 1, 0.5]  # halfway between the probe and the volume


def finish(scene, name):
    """Save the scene (SAVE_FIG) or open it in a window."""
    if SAVE_FIG:
        scene.image_scale = 2
        scene.show(screenshot=str(FIG_DIR / f"{SCENARIO}_{name}.png"))
    else:
        scene.show()


# %% 1. The truth in three planes.
shape = (220, 140, 100)
truth = phantom_map(VOLUME, shape, SC["tubes"], SC["spheres"])
x = np.linspace(*VOLUME["x_extent"], shape[0])
y = np.linspace(*VOLUME["y_extent"], shape[1])
z = np.linspace(*VOLUME["z_extent"], shape[2])
iy0 = np.argmin(np.abs(y))
iys = np.argmin(np.abs(y - sy))
iz0 = np.argmin(np.abs(z - SC["tier_z"]))

fig, axs = plt.subplots(1, 3, figsize=(14, 4.6))
ext_xz = [x[0], x[-1], z[-1], z[0]]
for ax, iy, title in [
    (axs[0], iy0, "y = 0 (tubes + wires)"),
    (axs[1], iys, f"y = {sy:+.0f} mm (sphere centred)"),
]:
    ax.imshow(
        truth[:, iy, :].T,
        origin="upper",
        cmap="gray",
        vmin=0,
        vmax=2,
        extent=ext_xz,
        aspect="equal",
    )
    for zw in SC["wire_z"]:
        ax.plot(SC["wire_x"], zw, "r+", ms=12, mew=2)
    ax.set(title=title, xlabel="x (mm)", ylabel="z (mm)")
axs[2].imshow(
    truth[:, :, iz0].T,
    origin="lower",
    cmap="gray",
    vmin=0,
    vmax=2,
    extent=[x[0], x[-1], y[0], y[-1]],
    aspect="equal",
)
axs[2].axvline(SC["wire_x"], color="r", lw=0.6, ls=":")
axs[2].set(title=f"C-plane z = {SC['tier_z']:g} mm", xlabel="x (mm)", ylabel="y (mm)")
fig.suptitle(f"'{SCENARIO}' phantom: the echogenicity truth (wires marked red)")
if SAVE_FIG:
    fig.savefig(
        FIG_DIR / f"{SCENARIO}_phantom_preview.png", dpi=150, bbox_inches="tight"
    )
else:
    plt.show()

# %% 2. The setup in 3-D: probe, virtual sources, scatterers.
pos, amp = build_phantom(SC)
print(f"{pos.shape[0]:,d} scatterers, {len(SC['vs_mm'])} diverging waves")
level = 20 * np.log10(np.abs(amp) / np.abs(amp).max() + 1e-12)
shown = level > -DB_RANGE
cloud = pv.PolyData(np.asarray(pos[shown], float))
cloud["echo (dB)"] = level[shown]

scene = dark_scene((900, 1000), SAVE_FIG)
add_probe(scene, probe)
add_virtual_sources(scene, SC["vs_mm"])
add_box(scene, VOLUME["x_extent"], VOLUME["y_extent"], VOLUME["z_extent"])
scene.add_mesh(
    cloud,
    scalars="echo (dB)",
    cmap=ECHO_CMAP,
    clim=[-DB_RANGE, 0],
    render_points_as_spheres=True,
    point_size=7,
    ambient=0.5,  # self-lit: each scatterer glows with its own echo level
    scalar_bar_args=colorbar_args("echo (dB)"),
)
frame(scene, focus, 70, azimuth_deg=-60)
finish(scene, "phantom_setup")

# %% 3. The true targets as solids.
scene = dark_scene((900, 1000), SAVE_FIG)
add_probe(scene, probe)
add_virtual_sources(scene, SC["vs_mm"])
add_box(scene, VOLUME["x_extent"], VOLUME["y_extent"], VOLUME["z_extent"])
y_len = np.ptp(VOLUME["y_extent"])
for (cx, cz), r, gain in SC["tubes"]:
    tube = pv.Cylinder(center=(cx, 0, cz), direction=(0, 1, 0), radius=r, height=y_len)
    scene.add_mesh(
        tube,
        color="#3fb6d9" if gain == 0 else "#ffb000",
        opacity=0.5 if gain == 0 else 0.8,
        smooth_shading=True,
        specular=0.6,  # a highlight that shows the curvature
    )
scene.add_mesh(
    pv.Sphere(radius=sr, center=(sx, sy, sz)),
    color="#ffb000",
    opacity=0.9,
    smooth_shading=True,
    specular=0.6,
)
for zw in SC["wire_z"]:
    wire = pv.Cylinder(
        center=(SC["wire_x"], 0, zw), direction=(0, 1, 0), radius=0.08, height=y_len
    )
    scene.add_mesh(wire, color="#ff5a5a", ambient=0.5)
frame(scene, focus, 70, azimuth_deg=-60)
finish(scene, "phantom_cloud")
