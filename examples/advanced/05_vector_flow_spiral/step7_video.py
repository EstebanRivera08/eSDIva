"""
Step 7: the whole study in one 3-D movie, for design 7.

A sketch in about 20 s, not a timed replay:

1. The blood flows along the tube at its Poiseuille speed, slowed down.
2. A few emissions: all 16 caps fire at once, each wave red for a +1 Hadamard sign
   and blue for -1 (a frame has 16 such emissions).
3. The centre disc and the 8 overlapping receive petals light up: each listens from
   its own angle.
4. One scatterer: its velocity (white) and, in each group's colour, the projection
   that group measures, along d = (a_tx + a_rx) / 2. Nine projections, three
   unknowns: the least-squares fit of step 4 turns them into one vector.
5. Every voxel: the scatterers fade and the measured vectors of step 5 grow in their
   place, next to the true flow in white; then a short turn around the vessel.

Nothing is simulated here: the positions come from the phantom of step 1 and the
vectors from out/<MACHINE>/ladder.pkl, written by step 5. The waves are drawn, not
computed: each is a spherical cap of the cap beam (+-33 degrees) growing at c.

    uv run examples/advanced/05_vector_flow_spiral/step7_video.py
"""

# %% Setup: colours, the probe and the firing caps.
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


# %% Small helpers: move the blood, draw a wave, aim the camera.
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


# %% Run: the movie, scene by scene.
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

    def flow(step=dt, azimuth=-60):
        """One movie frame: the blood moves on by `step` seconds of real time."""
        state["blood"] = advect(state["blood"], step)
        cells.points = state["blood"]
        camera(scene, state["focus"], state["distance"], azimuth)
        scene.write_frame()

    state = {"blood": blood, "focus": overview, "distance": 165}

    # 1. The blood flows.
    show_title("1  Blood flows through the tube")
    for f in range(72):
        flow(azimuth=-66 + 6 * ease(f / 71))

    # 2. A few emissions: all 16 caps fire, each with its Hadamard sign.
    show_title("2  16 caps fire, signs +1 / -1")
    firing.GetProperty().SetOpacity(1.0)
    shells = []
    for row in signs[:4]:  # a few emissions stand for the 16 of a frame
        for radius in np.linspace(abs(VIRTUAL_SOURCE_DEPTH_MM), 80, 18):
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
            flow(step=dt / 4)
    for actor in shells:
        scene.remove_actor(actor)
    firing.GetProperty().SetOpacity(0.0)

    # 3. The centre and the 8 petals listen.
    show_title("3  The centre and 8 petals listen")
    scene.remove_actor(probe_actor)
    groups = petals(8)
    for k, mask in enumerate(groups):
        scene.add_mesh(
            pv.PolyData(positions[mask] - [0, 0, 0.8 + 0.05 * k]),
            color=PETAL_COLORS[k],
            render_points_as_spheres=True,
            point_size=11,
        )
        for _ in range(4):
            flow()
    for _ in range(12):
        flow()

    # 4. One scatterer: each group measures one projection of its velocity.
    show_title("4  One scatterer, nine projections, one vector")
    point = vessel
    velocity_v = true_velocity(point[None])[0]
    scale = 45  # mm of arrow per m/s
    close_focus, close_distance = np.array([0.0, 0.0, 38.0]), 115
    for f in range(24):  # move in on the scatterer, keeping the probe in view
        zoom = ease((f + 1) / 24)
        cells_actor.GetProperty().SetOpacity(1 - 0.75 * zoom)
        state["focus"] = overview + (close_focus - overview) * zoom
        state["distance"] = 165 + (close_distance - 165) * zoom
        flow(step=dt / 2)
    source = np.array([0.0, 0.0, VIRTUAL_SOURCE_DEPTH_MM])
    a_tx = (point - source) / np.linalg.norm(point - source)
    extras = [
        scene.add_mesh(
            pv.Arrow(point, velocity_v, scale=scale * np.linalg.norm(velocity_v)),
            color="white",
        )
    ]
    for k, mask in enumerate(groups):
        receiver = positions[mask].mean(axis=0)
        extras.append(
            scene.add_mesh(
                pv.Line(receiver, point),
                color=PETAL_COLORS[k],
                opacity=0.8,
                line_width=2,
            )
        )
        for _ in range(2):
            flow(step=0)
    for k, mask in enumerate(groups):
        a_rx = point - positions[mask].mean(axis=0)
        d = a_tx + a_rx / np.linalg.norm(a_rx)
        d /= np.linalg.norm(d)
        m = float(velocity_v @ d)  # what Doppler measures along d
        extras.append(
            scene.add_mesh(
                pv.Arrow(
                    point, np.sign(m) * d, scale=scale * abs(m), shaft_radius=0.05
                ),
                color=PETAL_COLORS[k],
            )
        )
        for _ in range(4):
            flow(step=0)
    for _ in range(24):
        flow(step=0)
    for f in range(12):  # fade the sketch out before the full field comes in
        for actor in extras:
            actor.GetProperty().SetOpacity(1 - ease((f + 1) / 12))
        flow(step=0)
    for actor in extras:
        scene.remove_actor(actor)

    # 5. Every voxel: the echoes become vectors.
    show_title("5  Measured flow (colour), true flow (white)")
    truth_actor = scene.add_mesh(
        arrows(centres, true_velocity(centres), 5), color="white", opacity=0.0
    )
    measured_actor = None
    frames = 72
    for f in range(frames):
        grow = ease(f / (0.5 * frames))
        cells_actor.GetProperty().SetOpacity(0.25 * (1 - grow))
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
        focus = close_focus + (vessel - close_focus) * zoom
        camera(scene, focus, close_distance - 20 * zoom, -60)
        scene.write_frame()
    scene.remove_actor(cells_actor)

    # 6. A short turn around the vessel.
    frames = 84
    for f in range(frames):
        camera(scene, vessel, 95, -60 + 150 * ease(f / frames), elevation=0.35)
        scene.write_frame()
    scene.close()
    print(f"saved {path}")
