"""
Step 5 — the beamformed volume in 3-D.

Reads the compounded IQ volume step 4 saved (``out/<scenario>/IQ/iq_volume.npz``), so
nothing is beamformed again and the views redraw in seconds. Same look as the setup of
step 2: dark background, the probe on top, depth pointing down.

1. ``<scenario>_volume_3d.png`` — the B-mode as a glowing volume: bright speckle and
   targets stay visible, weak echoes turn transparent, so the empty cyst is a hole.
2. ``<scenario>_mpr_3d.png`` — three cut planes through the cyst, and the −6 dB
   surface of the bright targets in gold.

Run with:
    uv run examples/advanced/02_3d_phantom_volume/step5_visualize_volume.py
"""

# %% Setup.
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).parents[1]))  # advanced/, for config.py.
sys.path.insert(0, str(Path(__file__).parent))
from config import SAVE_FIG
from helpers import add_box, add_probe, colorbar_args, dark_scene, frame
from step1_define_phantom_TX_RX import FIG_DIR, IQ_DIR, SC, SCENARIO

from esdiva.utilities import to_dB

DB_RANGE = 30
CUT = (SC["tubes"][0][0][0], 0.0, SC["tier_z"])  # cut planes through the cyst
FIG_DIR.mkdir(parents=True, exist_ok=True)
probe = SC["make_probe"](SC["fc"])


def finish(scene, name):
    """Save the scene (SAVE_FIG) or open it in a window."""
    if SAVE_FIG:
        scene.image_scale = 2
        scene.show(screenshot=str(FIG_DIR / f"{SCENARIO}_{name}.png"))
    else:
        scene.show()


# %% Load the IQ volume and apply the same depth gain as step 4.
with np.load(IQ_DIR / "iq_volume.npz") as d:
    iq = d["iq"]
    x_mm, y_mm, z_mm = d["x_mm"], d["y_mm"], d["z_mm"]
# Depth-only gain from the lateral median envelope, the wire columns left out (a
# wire spans the whole elevation and would bias the median at its depths).
psf_mm = 1540.0 / SC["fc"] * 1e3 * SC["tier_z"] / SC["aperture_mm"]
no_wire_cols = np.abs(x_mm - SC["wire_x"]) > max(0.5, 1.5 * psf_mm)
profile = np.median(np.abs(iq[no_wire_cols]), axis=(0, 1))
smooth = gaussian_filter1d(profile, sigma=2.0 / SC["grid"]["dz"])
tgc = profile.max() / smooth.clip(min=profile.max() * 1e-3)
env_db = np.clip(to_dB(np.abs(iq) * tgc[None, None, :]), -DB_RANGE, 0.0)

image = pv.ImageData(
    dimensions=env_db.shape,
    spacing=(x_mm[1] - x_mm[0], y_mm[1] - y_mm[0], z_mm[1] - z_mm[0]),
    origin=(x_mm[0], y_mm[0], z_mm[0]),
)
image.point_data["B-mode (dB)"] = env_db.flatten(order="F")
extent = ([x_mm[0], x_mm[-1]], [y_mm[0], y_mm[-1]], [z_mm[0], z_mm[-1]])
centre = np.array([np.mean(e) for e in extent])
focus = centre * [1, 1, 0.6]  # between the probe and the volume

# %% 1. The B-mode as a glowing volume.
scene = dark_scene((900, 1000), SAVE_FIG)
add_probe(scene, probe)
add_box(scene, *extent)
# Opacity from -30 to 0 dB: weak echoes are see-through, so the speckle thins out and
# the empty cyst opens up, while the x4 targets and wires glow solid.
volume = scene.add_volume(
    image,
    scalars="B-mode (dB)",
    cmap="inferno",
    clim=[-DB_RANGE, 0],
    opacity=[0, 0, 0, 0, 0.02, 0.08, 0.25, 0.55, 0.85],
    mapper="smart",  # GPU ray casting (the dark scene uses FXAA, which keeps it working)
    scalar_bar_args=colorbar_args("B-mode (dB)"),
)
volume.mapper.SetAutoAdjustSampleDistances(False)
volume.mapper.SetSampleDistance(0.05)  # mm along each ray: smooth, no steps
frame(scene, focus, 60, azimuth_deg=-60)
finish(scene, "volume_3d")

# %% 2. Cut planes through the cyst, and the bright targets.
scene = dark_scene((900, 1000), SAVE_FIG)
add_probe(scene, probe)
add_box(scene, *extent)
scene.add_mesh(
    image.slice_orthogonal(x=CUT[0], y=CUT[1], z=CUT[2]),
    cmap="gray",
    clim=[-DB_RANGE, 0],
    scalar_bar_args=colorbar_args("B-mode (dB)"),
)
scene.add_mesh(
    image.contour([-6.0], scalars="B-mode (dB)"),
    color="#eda100",
    opacity=0.45,
    smooth_shading=True,
)
frame(scene, focus, 60, azimuth_deg=-60)
finish(scene, "mpr_3d")
