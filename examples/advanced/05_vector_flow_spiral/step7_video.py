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
vectors from out/<machine>/ladder.pkl, written by step 5. The waves are drawn, not
computed: each is a spherical cap of the cap beam (+-33 degrees) growing at c.

    uv run examples/advanced/05_vector_flow_spiral/step7_video.py
"""

# %% Setup: colours, the probe and the firing caps.
import pickle

import numpy as np
import pyvista as pv
from scipy.linalg import hadamard

from esdiva.plotting.scene_style import BACKGROUND, INK, OUTLINE, ease, look_at
from figures import FIG_FOLDER, SPEED_CMAP
from scoring import block_size, kept_blocks, trust
from settings import FIGURE_SUFFIX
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
    unit,
    wrap_along,
)
from step2_design_transmits import DESIGNS
from step4_doppler_and_receive import petals
from step5_strategies import RESULTS_FILE

FPS = 24
SLOW_MOTION = 100  # the blood moves 100x slower than in life
DT = 1 / (FPS * SLOW_MOTION)  # real time between two movie frames (s)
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
OVERVIEW = np.array([0.0, 0.0, 27.0])  # frames the probe and the vessel
CLOSE_UP, CLOSE_DISTANCE = np.array([0.0, 0.0, 38.0]), 115
VESSEL = VESSEL_CENTER_MM.astype(float)

positions = spiral_positions()
caps = DESIGNS["16 caps on two rings"].caps
sources = positions[caps] + [0, 0, VIRTUAL_SOURCE_DEPTH_MM]


# %% Small helpers: move the blood, draw a wave, draw arrows.
def advect(blood, dt):
    """Move each scatterer along the tube by its Poiseuille speed (wraps at the ends)."""
    offset = blood - VESSEL_CENTER_MM
    along = offset @ FLOW_DIRECTION
    across = offset - along[:, None] * FLOW_DIRECTION
    speed_mm_s = 1e3 * np.linalg.norm(true_velocity(blood), axis=-1)
    along = wrap_along(along + speed_mm_s * dt)
    return VESSEL_CENTER_MM + along[:, None] * FLOW_DIRECTION + across


def wave(source, radius):
    """One cap's diverging wave: a spherical cap of the beam, `radius` mm from its
    virtual source."""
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


# %% The movie: a scene, the moving blood, and the camera.
class Movie:
    """The scene and what changes from frame to frame: the blood and the camera."""

    def __init__(self, blood, path):
        self.scene = pv.Plotter(off_screen=True, window_size=(1280, 720))
        self.scene.set_background(BACKGROUND[0], top=BACKGROUND[1])
        # SSAA, not dark_scene's FXAA: no volumes here, and it keeps points finely drawn.
        self.scene.enable_anti_aliasing("ssaa")
        self.blood = blood
        self.focus, self.distance = OVERVIEW, 165
        self._draw_static()
        self.scene.open_movie(str(path), framerate=FPS, quality=5)

    def _draw_static(self):
        """Probe, firing caps (hidden), vessel, tissue box, blood and the title."""
        scene = self.scene
        disc = pv.Disc((0, 0, -0.6), 0, 1.06 * APERTURE_RADIUS_MM, (0, 0, 1), c_res=90)
        scene.add_mesh(disc, color="#2a3140")
        self.probe = scene.add_mesh(
            pv.PolyData(positions - [0, 0, 0.8]),
            color="#7c8696",
            render_points_as_spheres=True,
            point_size=9,
        )
        self.firing = scene.add_mesh(
            pv.PolyData(positions[caps] - [0, 0, 1.2]),
            color="#ffd166",
            render_points_as_spheres=True,
            point_size=16,
            opacity=0.0,
        )
        tube = pv.Cylinder(
            VESSEL_CENTER_MM, FLOW_DIRECTION, VESSEL_RADIUS_MM, VESSEL_LENGTH_MM
        )
        scene.add_mesh(tube, color="#9aa4b2", opacity=0.12)
        box = pv.Box([v for k in "xyz" for v in TISSUE_BOX_MM[k]]).outline()
        scene.add_mesh(box, color=OUTLINE, line_width=1)
        self.cells = pv.PolyData(self.blood)
        self.cells["speed (m/s)"] = np.linalg.norm(true_velocity(self.blood), axis=-1)
        self.cells_actor = scene.add_mesh(
            self.cells,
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
        self._title = scene.add_text("", position=(28, 668), font_size=15, color=INK)

    def title(self, text):
        self._title.SetInput(text)

    def camera(self, focus, distance, azimuth_deg, elevation=0.3):
        """Look at `focus` from `distance` mm; `elevation` is the rise over run."""
        look_at(
            self.scene, focus, distance, azimuth_deg, np.degrees(np.arctan(elevation))
        )

    def frame(self, step=DT, azimuth=-60):
        """One movie frame: the blood moves on by `step` seconds of real time."""
        self.blood = advect(self.blood, step)
        self.cells.points = self.blood
        self.camera(self.focus, self.distance, azimuth)
        self.scene.write_frame()


# %% The scenes, in order.
def scene_flow(movie):
    movie.title("1  Blood flows through the tube")
    for f in range(72):
        movie.frame(azimuth=-66 + 6 * ease(f / 71))


def scene_emissions(movie):
    """A few emissions stand for the 16 of a frame: every cap fires, red +1, blue -1."""
    movie.title("2  16 caps fire, signs +1 / -1")
    movie.firing.GetProperty().SetOpacity(1.0)
    shells = []
    for row in hadamard(len(caps))[:4]:
        for radius in np.linspace(abs(VIRTUAL_SOURCE_DEPTH_MM), 80, 18):
            for actor in shells:
                movie.scene.remove_actor(actor)
            shells = [
                movie.scene.add_mesh(
                    wave(source, radius),
                    color="#e34948" if sign > 0 else "#2a78d6",
                    opacity=0.3,
                    smooth_shading=True,
                )
                for source, sign in zip(sources, row)
            ]
            movie.frame(step=DT / 4)
    for actor in shells:
        movie.scene.remove_actor(actor)
    movie.firing.GetProperty().SetOpacity(0.0)


def scene_listen(movie, groups):
    movie.title("3  The centre and 8 petals listen")
    movie.scene.remove_actor(movie.probe)
    for k, mask in enumerate(groups):
        movie.scene.add_mesh(
            pv.PolyData(positions[mask] - [0, 0, 0.8 + 0.05 * k]),
            color=PETAL_COLORS[k],
            render_points_as_spheres=True,
            point_size=11,
        )
        for _ in range(4):
            movie.frame()
    for _ in range(12):
        movie.frame()


def scene_projections(movie, groups):
    """Zoom on one scatterer; each group draws its ray, then the projection it measures."""
    movie.title("4  One scatterer, nine projections, one vector")
    point = VESSEL
    velocity = true_velocity(point[None])[0]
    scale = 45  # mm of arrow per m/s
    for f in range(24):  # move in, keeping the probe in view
        zoom = ease((f + 1) / 24)
        movie.cells_actor.GetProperty().SetOpacity(1 - 0.75 * zoom)
        movie.focus = OVERVIEW + (CLOSE_UP - OVERVIEW) * zoom
        movie.distance = 165 + (CLOSE_DISTANCE - 165) * zoom
        movie.frame(step=DT / 2)

    add = movie.scene.add_mesh
    extras = [
        add(
            pv.Arrow(point, velocity, scale=scale * np.linalg.norm(velocity)),
            color="white",
        )
    ]
    for k, mask in enumerate(groups):  # the ray from each group's centre
        receiver = positions[mask].mean(axis=0)
        line = pv.Line(receiver, point)
        extras.append(add(line, color=PETAL_COLORS[k], opacity=0.8, line_width=2))
        for _ in range(2):
            movie.frame(step=0)
    a_tx = unit(point - np.array([0.0, 0.0, VIRTUAL_SOURCE_DEPTH_MM]))
    for k, mask in enumerate(groups):  # what Doppler measures along each d
        d = unit(a_tx + unit(point - positions[mask].mean(axis=0)))
        m = float(velocity @ d)
        arrow = pv.Arrow(point, np.sign(m) * d, scale=scale * abs(m), shaft_radius=0.05)
        extras.append(add(arrow, color=PETAL_COLORS[k]))
        for _ in range(4):
            movie.frame(step=0)
    for _ in range(24):
        movie.frame(step=0)
    for f in range(12):  # fade the sketch out before the full field comes in
        for actor in extras:
            actor.GetProperty().SetOpacity(1 - ease((f + 1) / 12))
        movie.frame(step=0)
    for actor in extras:
        movie.scene.remove_actor(actor)


def scene_vectors(movie, centres, vectors):
    """The scatterers fade, the measured vectors grow next to the true flow (white)."""
    movie.title("5  Measured flow (colour), true flow (white)")
    scene = movie.scene
    truth = scene.add_mesh(
        arrows(centres, true_velocity(centres), 5), color="white", opacity=0.0
    )
    measured = None
    frames = 72
    for f in range(frames):
        grow = ease(f / (0.5 * frames))
        movie.cells_actor.GetProperty().SetOpacity(0.25 * (1 - grow))
        truth.GetProperty().SetOpacity(0.35 * grow)
        if measured is not None:
            scene.remove_actor(measured)
        measured = scene.add_mesh(
            arrows(centres, vectors, 6 * max(grow, 0.02)),
            scalars="speed (m/s)",
            cmap=SPEED_CMAP,
            clim=[0, PEAK_VELOCITY],
            show_scalar_bar=False,
        )
        zoom = ease(f / frames)
        movie.camera(
            CLOSE_UP + (VESSEL - CLOSE_UP) * zoom, CLOSE_DISTANCE - 20 * zoom, -60
        )
        scene.write_frame()
    scene.remove_actor(movie.cells_actor)


def scene_turn(movie):
    frames = 84
    for f in range(frames):
        movie.camera(VESSEL, 95, -60 + 150 * ease(f / frames), elevation=0.35)
        movie.scene.write_frame()


# %% Run: the movie, scene by scene.
if __name__ == "__main__":
    blood = np.asarray(build_phantom(1)[0][0], float)
    blood = blood[np.linalg.norm(true_velocity(blood), axis=-1) > 0]
    results = pickle.loads(RESULTS_FILE.read_bytes())
    velocity, flow_power, residual = results["best"]
    voxels = results["voxels"]
    centres, vectors, kept = kept_blocks(
        voxels, velocity, trust(flow_power, residual), block_size(voxels)
    )

    path = FIG_FOLDER / f"step7_vector_flow{FIGURE_SUFFIX}.mp4"
    movie = Movie(blood, path)
    groups = petals(8)
    scene_flow(movie)
    scene_emissions(movie)
    scene_listen(movie, groups)
    scene_projections(movie, groups)
    scene_vectors(movie, centres[kept], vectors[kept])
    scene_turn(movie)
    movie.scene.close()
    print(f"saved {path}")

# %% [markdown]
# **Where next.** Change `MACHINE` in `settings.py`, or one design of step 5, and rerun
# steps 3 to 6 to see what it changes.
