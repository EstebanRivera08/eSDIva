"""
Step 7: the whole study in one 3-D movie, for design 7.

Four scenes, about 30 s:

1. The blood flows. Red cells (scatterers) move along the tube at the Poiseuille
   speed, fast on the axis and still at the wall, slowed down so the eye can follow.
2. One frame is fired. With Hadamard coding all 16 caps fire at every one of the 16
   emissions; each cap sends a diverging wave from its virtual source, red for a +1
   sign, blue for -1. Then the centre disc and the 8 overlapping receive petals
   listen, each from its own angle.
3. The echoes become vectors. The scatterers fade and the measured velocity of
   step 5 grows in its place (2 mm blocks, coloured by speed), next to the true
   flow in white.
4. A turn around the vessel.

Nothing is simulated here: the positions come from the phantom of step 1 and the
vectors from out/<MACHINE>/ladder.pkl, written by step 5. The waves are drawn, not
computed: each is a spherical cap of the cap beam (+-33 degrees) growing at c.

    uv run examples/advanced/vector_flow_spiral/step7_video.py
"""

import pickle

import numpy as np
import pyvista as pv
from scipy.linalg import hadamard

from helpers import (
    FIG_FOLDER,
    SCORE_POOL_MM,
    SPEED_CMAP,
    kept_blocks,
    trust,
    voxel_step,
)
from step1_probe_and_phantom import (
    APERTURE_RADIUS_MM,
    CAP_BEAM_HALF_ANGLE_DEG,
    FLOW_DIRECTION,
    PEAK_VELOCITY,
    TISSUE_BOX_MM,
    VESSEL_CENTER_MM,
    VESSEL_LENGTH_MM,
    VESSEL_RADIUS_MM,
    VIRTUAL_SOURCE_DEPTH_MM,
    build_phantom,
    spiral_positions,
    true_velocity,
)
from step2_design_transmits import DESIGNS
from step4_doppler_and_receive import petals
from settings import FIGURE_SUFFIX
from step5_strategies import RESULTS_FILE

FPS = 24
SLOW_MOTION = 100  # the blood moves 100x slower than in life
BACKGROUND = ("#0b0e13", "#1d2433")  # bottom, top
INK = "#f2f4f7"
PETAL_COLORS = [
    "#f2f4f7",
    "#2a78d6",
    "#1baf7a",
    "#eda100",
    "#eb6834",
    "#e34948",
    "#d64fa0",
    "#6250d6",
    "#3fb6d9",
]

positions = spiral_positions()
caps = DESIGNS["16 caps on two rings"].caps
sources = positions[caps] + [0, 0, VIRTUAL_SOURCE_DEPTH_MM]
signs = hadamard(len(caps))


def advect(blood, dt):
    """Move each scatterer along the tube by its Poiseuille speed; blood leaving one
    end comes back at the other, as in the phantom of step 1."""
    offset = blood - VESSEL_CENTER_MM
    along = offset @ FLOW_DIRECTION
    across = offset - along[:, None] * FLOW_DIRECTION
    speed_mm_s = 1e3 * np.linalg.norm(true_velocity(blood), axis=-1)
    along = (along + speed_mm_s * dt + VESSEL_LENGTH_MM / 2) % VESSEL_LENGTH_MM
    along -= VESSEL_LENGTH_MM / 2
    return VESSEL_CENTER_MM + along[:, None] * FLOW_DIRECTION + across


def wave(source, radius):
    """The diverging wave of one cap: a spherical cap of the beam, centred on its
    virtual source, `radius` mm from it."""
    return pv.Sphere(
        radius,
        source,
        direction=(0, 0, 1),
        theta_resolution=40,
        phi_resolution=12,
        end_phi=CAP_BEAM_HALF_ANGLE_DEG,
    )


def arrows(centres, vectors, factor):
    cloud = pv.PolyData(centres)
    cloud["velocity"] = vectors
    cloud["speed (m/s)"] = np.linalg.norm(vectors, axis=-1)
    return cloud.glyph(orient="velocity", scale="speed (m/s)", factor=factor)


def camera(scene, focus, distance, azimuth_deg, elevation=0.3):
    """Look at `focus` from `distance` mm, turning `azimuth_deg` around the depth axis;
    depth points down on screen, so the probe sits on top."""
    angle = np.deg2rad(azimuth_deg)
    view = np.array([np.cos(angle), np.sin(angle), -elevation])
    scene.camera.focal_point = focus
    scene.camera.position = focus + distance * view / np.linalg.norm(view)
    scene.camera.up = (0, 0, -1)


def ease(t):
    t = float(np.clip(t, 0, 1))
    return t * t * (3 - 2 * t)


if __name__ == "__main__":
    blood = np.asarray(build_phantom(1)[0][0], float)
    blood = blood[np.linalg.norm(true_velocity(blood), axis=-1) > 0]
    results = pickle.loads(RESULTS_FILE.read_bytes())
    velocity, flow_power, residual = results["best"]
    voxels = results["voxels"]
    block = tuple(int(round(SCORE_POOL_MM / s)) for s in voxel_step(voxels))
    centres, vectors, kept = kept_blocks(
        voxels, velocity, trust(flow_power, residual), block
    )
    centres, vectors = centres[kept], vectors[kept]

    scene = pv.Plotter(off_screen=True, window_size=(1280, 720))
    scene.set_background(BACKGROUND[0], top=BACKGROUND[1])
    scene.enable_anti_aliasing("ssaa")
    scene.add_mesh(
        pv.Disc((0, 0, -0.6), 0, 1.06 * APERTURE_RADIUS_MM, (0, 0, 1), c_res=90),
        color="#2a3140",
    )
    probe_actor = scene.add_mesh(
        pv.PolyData(positions - [0, 0, 0.8]),
        color="#7c8696",
        render_points_as_spheres=True,
        point_size=9,
    )
    firing = scene.add_mesh(
        pv.PolyData(positions[caps] - [0, 0, 1.2]),
        color="#ffd166",
        render_points_as_spheres=True,
        point_size=16,
        opacity=0.0,
    )
    scene.add_mesh(
        pv.Cylinder(
            VESSEL_CENTER_MM, FLOW_DIRECTION, VESSEL_RADIUS_MM, VESSEL_LENGTH_MM
        ),
        color="#9aa4b2",
        opacity=0.12,
    )
    scene.add_mesh(
        pv.Box([v for k in "xyz" for v in TISSUE_BOX_MM[k]]).outline(),
        color="#3a4456",
        line_width=1,
    )
    cells = pv.PolyData(blood)
    cells["speed (m/s)"] = np.linalg.norm(true_velocity(blood), axis=-1)
    cells_actor = scene.add_mesh(
        cells,
        scalars="speed (m/s)",
        cmap=SPEED_CMAP,
        clim=[0, PEAK_VELOCITY],
        render_points_as_spheres=True,
        point_size=6,
        scalar_bar_args={
            "title": "speed (m/s)",
            "color": INK,
            "vertical": True,
            "position_x": 0.88,
            "fmt": "%.1f",
            "position_y": 0.25,
            "height": 0.5,
            "width": 0.04,
            "title_font_size": 14,
            "label_font_size": 12,
        },
    )
    title = scene.add_text("", position=(28, 668), font_size=15, color=INK)

    def show_title(text):
        title.SetInput(text)

    path = FIG_FOLDER / f"step7_vector_flow{FIGURE_SUFFIX}.mp4"
    scene.open_movie(str(path), framerate=FPS, quality=5)
    vessel = VESSEL_CENTER_MM.astype(float)
    overview = np.array([0.0, 0.0, 27.0])  # frames the probe and the vessel
    dt = 1 / (FPS * SLOW_MOTION)

    # 1. The blood flows.
    show_title("1  Blood flows through the tube")
    for f in range(8 * FPS):
        camera(scene, overview, 165, -70 + 10 * f / (8 * FPS))
        blood = advect(blood, dt)
        cells.points = blood
        scene.write_frame()

    # 2. One frame: 16 Hadamard-coded emissions, then the receive petals listen.
    show_title("2  16 caps fire together, signs +1 / -1 (Hadamard)")
    firing.GetProperty().SetOpacity(1.0)
    shells = []
    durations = [22] * 4 + [7] * 12  # the first emissions slowly, then quicker
    for row, length in zip(signs, durations):
        for radius in np.linspace(abs(VIRTUAL_SOURCE_DEPTH_MM), 80, length):
            for actor in shells:
                scene.remove_actor(actor)
            shells = [
                scene.add_mesh(
                    wave(source, radius),
                    color="#e34948" if sign > 0 else "#2a78d6",
                    opacity=0.3,
                    smooth_shading=True,
                )
                for source, sign in zip(sources, row)
            ]
            camera(scene, overview, 165, -60)
            blood = advect(blood, dt / 4)
            cells.points = blood
            scene.write_frame()
    for actor in shells:
        scene.remove_actor(actor)
    firing.GetProperty().SetOpacity(0.0)
    show_title("2  The centre and 8 petals listen, each from its own angle")
    scene.remove_actor(probe_actor)
    for k, mask in enumerate(petals(8)):
        scene.add_mesh(
            pv.PolyData(positions[mask] - [0, 0, 0.8 + 0.05 * k]),
            color=PETAL_COLORS[k],
            render_points_as_spheres=True,
            point_size=11,
        )
        for _ in range(4):
            scene.write_frame()
    for _ in range(FPS):
        scene.write_frame()

    # 3. The echoes become vectors.
    show_title("3  Measured flow (colour) and true flow (white)")
    truth_actor = scene.add_mesh(
        arrows(centres, true_velocity(centres), 5), color="white", opacity=0.0
    )
    measured_actor = None
    frames = 6 * FPS
    for f in range(frames):
        grow = ease(f / (0.5 * frames))
        cells_actor.GetProperty().SetOpacity(1 - grow)
        truth_actor.GetProperty().SetOpacity(0.35 * grow)
        if measured_actor is not None:
            scene.remove_actor(measured_actor)
        measured_actor = scene.add_mesh(
            arrows(centres, vectors, 6 * max(grow, 0.02)),
            scalars="speed (m/s)",
            cmap=SPEED_CMAP,
            clim=[0, PEAK_VELOCITY],
            show_scalar_bar=False,
        )
        zoom = ease(f / frames)
        camera(scene, overview + (vessel - overview) * zoom, 165 - 70 * zoom, -60)
        blood = advect(blood, dt)
        cells.points = blood
        scene.write_frame()
    scene.remove_actor(cells_actor)

    # 4. A turn around the vessel.
    show_title("4  Design 7, seen from every side")
    frames = 8 * FPS
    for f in range(frames):
        camera(scene, vessel, 100, -60 + 360 * ease(f / frames), elevation=0.35)
        scene.write_frame()
    scene.close()
    print(f"saved {path}")
