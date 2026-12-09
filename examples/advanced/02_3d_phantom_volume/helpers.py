"""The 3-D scenes of this study: eSDIva's dark scene style, plus the probe and phantom.

Shared by step 2 (the setup before simulating) and step 5 (the beamformed volume), so
both read like one study: depth points down, the probe sits on top. The probe is drawn
in cyan and the echoes in a warm colour map, so both stand out on the dark background.
"""

import sys
from pathlib import Path

import numpy as np
import pyvista as pv

from esdiva.plotting import colorbar_args, dark_scene, look_at  # noqa: F401
from esdiva.plotting.scene_style import OUTLINE

sys.path.insert(0, str(Path(__file__).parents[1]))  # advanced/, for config.py.
from config import SAVE_FIG  # noqa: E402

ECHO_CMAP = "inferno"  # dim purple speckle -> bright yellow targets
PROBE_CYAN = "#5fd3f3"  # the elements
AMBER = "#ffd166"  # virtual sources


def finish(scene, path):
    """Save the scene to `path` (SAVE_FIG) or open it in a window."""
    if SAVE_FIG:
        scene.image_scale = 2
        scene.show(screenshot=str(path))
    else:
        scene.show()


def frame(scene, focus, distance, azimuth_deg):
    """`look_at` from that direction, then fit everything in the frame."""
    look_at(scene, focus, distance, azimuth_deg, elevation_deg=20)
    scene.reset_camera()  # same direction, everything in frame
    scene.camera.zoom(1.15)


def add_probe(scene, probe):
    """The probe face: a dark plate outlined in cyan, one bright dot per element."""
    centres = np.asarray(probe.element_centers) * 1e3  # m -> mm
    lo, hi = centres.min(axis=0), centres.max(axis=0)
    pad = 0.6
    plate = pv.Box((lo[0] - pad, hi[0] + pad, lo[1] - pad, hi[1] + pad, -0.2, 0.0))
    scene.add_mesh(plate, color="#1f2a3a", specular=0.4)
    scene.add_mesh(plate.outline(), color=PROBE_CYAN, line_width=2)
    scene.add_mesh(  # just above the plate, on the side the camera sees
        pv.PolyData(centres - [0, 0, 0.35]),
        color=PROBE_CYAN,
        render_points_as_spheres=True,
        point_size=7,
        ambient=0.6,  # self-lit, so the elements glow rather than shade
    )


def add_box(scene, x_extent, y_extent, z_extent):
    """Thin outline of the imaged volume."""
    scene.add_mesh(
        pv.Box((*x_extent, *y_extent, *z_extent)).outline(), color=OUTLINE, line_width=1
    )


def add_virtual_sources(scene, sources_mm):
    """The points behind the probe from which each diverging wave seems to leave."""
    scene.add_mesh(
        pv.PolyData(np.asarray(sources_mm, float)),
        color=AMBER,
        render_points_as_spheres=True,
        point_size=10,
        ambient=0.6,
    )
