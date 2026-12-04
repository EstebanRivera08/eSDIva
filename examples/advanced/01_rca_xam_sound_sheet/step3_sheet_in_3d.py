"""
Step 3 — the sheet in 3-D, next to the probe.

The same three pulses fired onto a YZ plane through the bisector show the sheet
face-on: it runs the whole length of the bars. Both xAM RMS planes (XZ across the
sheet, YZ along it) are drawn with the probe, each array coloured by its
apodization (the fired sub-aperture stands out).

Run with:
    uv run examples/advanced/01_rca_xam_sound_sheet/step3_sheet_in_3d.py
"""

# %% The xAM sheet across the bars (XZ) and along them (YZ).
import numpy as np
import pyvista as pv
from step1_xam_sequence import (
    FIG_FOLDER,
    SAVE_FIG,
    SCALE,
    cols,
    grid,
    left,
    rca,
    right,
    three_pulses,
    x_mid,
)

from esdiva.plotting import plot3D_pressure_slices
from esdiva.utilities import to_dB


def xam_rms(plane):
    """RMS over time of 2·p_L·p_R on ``plane``, a `Field` with the time axis gone."""
    p1, p2, p3 = three_pulses(plane)
    return np.sqrt(((p1**2 - p2**2 - p3**2) ** 2).mean(axis=0))


xam_map = xam_rms(grid)  # (Nx, 1, Nz), across the sheet
x = xam_map.coords["x"]
x_sheet = float(x[np.argmin(np.abs(x - x_mid))])  # grid column nearest the bisector
grid_yz = {**grid, "x_extent": [x_sheet] * 2, "dx": 0, "y_extent": [-4, 4], "dy": 0.05}
xam_yz = xam_rms(grid_yz)  # (1, Ny, Nz), along the sheet

# %% Both planes with the probe.
# One dB reference for both planes, so their levels compare.
ref = max(xam_map.data.max(), xam_yz.data.max())
cols.apodization = (left | right).astype(float)  # colour the fired sub-aperture
OPACITY = 0.6  # see-through surfaces: planes and bars behind stay visible
plotter = pv.Plotter(window_size=[900, 700], off_screen=SAVE_FIG)
plotter.image_scale = SCALE  # screenshot at SCALE x the window, fonts in proportion
plotter.enable_depth_peeling()  # correct ordering of overlapping transparent faces
# Rows share the face with the columns; drawn 0.05 mm apart (display only).
for array, shift, cmap, x_bar, opa in (
    (cols, None, "cool", 0.80, OPACITY),
    (rca.rows, [0, 0, -0.05], "winter", 0.10, 1),
):
    array.add_to_plotter(
        plotter,
        shift_mm=shift,
        cmap=cmap,
        opacity=opa,
        show_edges=True,
        ambient=0.3,  # let the light below shade the bars
        scalar_bar_args={  # distinct titles, else PyVista merges the two bars
            "title": f"{array.name}\nApodization",
            "vertical": True,
            "position_x": x_bar,
            "position_y": 0.3,
        },
    )
xam_bar = {
    "title": "xAM RMS (dB)",
    "vertical": False,
    "height": 0.08,
    "width": 0.4,
    "position_x": 0.3,
    "position_y": 0.05,
}
for m in (xam_map, xam_yz):
    plot3D_pressure_slices(
        np.maximum(to_dB(m.data, vmax=ref), -30),
        coords=m.coords,
        plotter=plotter,
        show_fig=False,
        scalars="xAM RMS (dB)",  # one name, one shared colour bar
        clim=[-30, 0],
        opacity=OPACITY,
        lighting=False,  # flat colours read as the dB scale
        scalar_bar_args=xam_bar,
    )
# Light from below: deep in the field (+z), aimed back at the probe face.
plotter.remove_all_lights()
plotter.add_light(pv.Light(position=(0, 0, 30), focal_point=(0, 0, 0)))
plotter.view_vector((1.3, -1.0, -1.1), viewup=(0, 0, -1))  # depth points down
plotter.camera_position = [
    (-9.17, -18.67, 9.92),
    (-0.24, -0.79, 4.19),
    (-0.12, -0.25, -0.96),
]
if SAVE_FIG:
    FIG_FOLDER.mkdir(parents=True, exist_ok=True)
plotter.show(screenshot=FIG_FOLDER / "step3_sheet_in_3d.png" if SAVE_FIG else False)
