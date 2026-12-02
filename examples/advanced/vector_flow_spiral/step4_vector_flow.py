"""
Step 4: from several Doppler projections to one 3-D velocity vector.

A Doppler measurement sees only how fast the round-trip path changes. The wave leaves the
transmit source along a_tx and comes back to the receiver along a_rx, so one measurement
gives one projection of the velocity:

    v_measured = v . (a_tx + a_rx) / 2

Listen with five groups of caps (the centre of the spiral and four outer petals) and each
group looks at the vessel from a different angle. Five projections of one vector, three
unknowns: a least-squares fit per voxel returns (vx, vy, vz), and what the fit leaves
over (the residual) says how well the five projections agree.

    uv run examples/advanced/vector_flow_spiral/step4_vector_flow.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from scipy.ndimage import map_coordinates

from step1_spiral_probe import (
    APERTURE_RADIUS_MM,
    C,
    beamform,
    diverging_transmits,
    listening_probe,
    make_probe,
    spiral_positions,
)
from step2_flow_phantom import (
    FLOW_DIRECTION,
    NYQUIST_VELOCITY,
    PEAK_VELOCITY,
    PRF_EMISSION,
    TISSUE_BOX_MM,
    VESSEL_CENTER_MM,
    VESSEL_LENGTH_MM,
    VESSEL_RADIUS_MM,
    true_velocity,
)
from step3_acquire_rf import RF_FOLDER
from settings import VOXEL_MM

sys.path.insert(0, str(Path(__file__).parents[1] / "flow_doppler"))
from config import SAVE_FIG, fig_folder  # noqa: E402
from doppler_tools import echo_center_frequency, iq2doppler, rf2iq, wfilt  # noqa: E402

from esdiva.io import RFDataset  # noqa: E402

FIG_FOLDER = fig_folder(__file__)  # expected/ or out/ next to this script.

# The beamformed volume is the simulated phantom box, nothing more.
GRID_MM = {
    "x_extent": list(TISSUE_BOX_MM["x"]),
    "y_extent": list(TISSUE_BOX_MM["y"]),
    "z_extent": list(TISSUE_BOX_MM["z"]),
    "dx": VOXEL_MM,
    "dy": VOXEL_MM,
    "dz": 0.25,  # samples the carrier along depth, as the Doppler phase needs
}
DEPTH_SAMPLING_HZ = C / (2 * GRID_MM["dz"] * 1e-3)
POOL_MM = 2.0  # side of the blocks the arrows are averaged over

positions = spiral_positions()
probe = listening_probe(positions)


def receive_groups(positions):
    """The centre of the spiral and four outer petals, each looking from its own angle."""
    radius = np.hypot(positions[:, 0], positions[:, 1])
    azimuth = np.degrees(np.arctan2(positions[:, 1], positions[:, 0]))
    outer = radius > APERTURE_RADIUS_MM / 2
    return {
        "centre": ~outer,
        "+x": outer & (np.abs(azimuth) < 45),
        "+y": outer & (np.abs(azimuth - 90) < 45),
        "-x": outer & (np.abs(azimuth) > 135),
        "-y": outer & (np.abs(azimuth + 90) < 45),
    }


def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def sensitivity(points, transmit_events, listening):
    """Direction (a_tx + a_rx)/2 that one transmit group + receive group projects onto.

    A compounded group sums waves from several sources, so its Doppler phase follows
    their average direction.
    """
    from_transmit = np.mean(
        [unit(points - event["virtual_source_mm"]) for event in transmit_events], axis=0
    )
    to_receiver = unit(points - positions[listening].mean(axis=0))
    return (from_transmit + to_receiver) / 2


def doppler_iq(rf, coords, frame_events, group, listening=None, echo_frequency=None):
    """Clutter-filtered IQ ensemble of one transmit group heard by one receive group.

    `frame_events` is one frame of emissions, repeated in `rf` frame after frame; the
    events of `group` are compounded coherently into one image per frame. The echo
    frequency is measured on the beamformed frames unless given.
    """
    events = [frame_events[i] for i in group]
    frames = []
    for frame in range(len(rf) // len(frame_events)):
        emissions = [frame * len(frame_events) + i for i in group]
        frame_coords = {
            "dt": coords["dt"],
            "t0_per_event": coords["t0_per_event"][emissions],
        }
        volume, axes = beamform(
            rf[emissions], frame_coords, events, probe, GRID_MM, listening
        )
        frames.append(volume)
    frames = np.stack(frames)
    if echo_frequency is None:
        echo_frequency = echo_center_frequency(frames, 1 / DEPTH_SAMPLING_HZ)
    voxels = np.stack(np.meshgrid(*axes.values(), indexing="ij"), axis=-1)
    iq = wfilt(rf2iq(frames, DEPTH_SAMPLING_HZ, echo_frequency))
    return iq, echo_frequency, voxels, axes


def estimate_vectors(rf, coords, frame_events, transmit_groups):
    """Per-voxel 3-D velocity from every (transmit group, receive group) pair.

    Every pair gives one Doppler projection along (a_tx + a_rx)/2; the least-squares
    vector is pinv(A) @ projections. Also returns the summed flow power and the RMS
    residual (m/s) of the fit: projections that disagree flag a voxel not to trust.
    """
    prf_doppler = PRF_EMISSION / len(frame_events)
    projections, sensitivities, power = [], [], []
    echo_frequency = None
    for group in transmit_groups:
        events = [frame_events[i] for i in group]
        for listening in receive_groups(positions).values():
            iq, echo_frequency, voxels, axes = doppler_iq(
                rf, coords, frame_events, group, listening, echo_frequency
            )
            projection, flow_power = iq2doppler(iq, prf_doppler, echo_frequency, c=C)
            projections.append(projection)
            sensitivities.append(sensitivity(voxels, events, listening))
            power.append(flow_power)
    directions = np.stack(sensitivities, axis=-2)
    measured = np.stack(projections, axis=-1)
    velocity = (np.linalg.pinv(directions) @ measured[..., None])[..., 0]
    misfit = measured - (directions @ velocity[..., None])[..., 0]
    residual = np.sqrt(np.mean(misfit**2, axis=-1))
    return velocity, np.sum(power, axis=0), residual, voxels, axes


def vessel_core(voxels):
    """Voxels where the true flow is above half its peak: the lumen, away from the wall."""
    return np.linalg.norm(true_velocity(voxels), axis=-1) > 0.5 * PEAK_VELOCITY


def vessel_core_errors(velocity, voxels):
    """Bias and standard deviation of (vx, vy, vz) in % of the peak velocity, and the
    angle between estimated and true vectors (mean, SD), over the vessel core."""
    core = vessel_core(voxels)
    estimate, truth = velocity[core], true_velocity(voxels)[core]
    error = 100 * (estimate - truth) / PEAK_VELOCITY
    cosine = np.sum(unit(estimate) * unit(truth), axis=-1)
    angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    return {
        "bias (% of peak)": error.mean(axis=0),
        "SD (% of peak)": error.std(axis=0),
        "direction error (deg)": np.array([angle.mean(), angle.std()]),
    }


def trust(flow_power, residual):
    """How far to believe a voxel: a strong blood echo whose five projections agree.

    Flow power is the echo strength after the clutter filter; the residual is the
    disagreement between projections (m/s). The floor (5 % of peak) keeps a voxel
    whose projections agree by chance from dominating.
    """
    return flow_power / (residual**2 + (0.05 * PEAK_VELOCITY) ** 2)


def pool(values, weight, block):
    """Trust-weighted mean of `values` (..., k) over blocks of `block` samples per axis.

    Returns the pooled values and each block's summed weight. Works on a 3-D volume
    or a 2-D plane alike; samples past the last whole block are dropped.
    """
    shape = [n // b * b for n, b in zip(weight.shape, block)]
    crop = tuple(slice(0, n) for n in shape)
    split = [d for n, b in zip(shape, block) for d in (n // b, b)]
    w = np.nan_to_num(weight[crop]).reshape(split)
    v = np.nan_to_num(values[crop]).reshape(*split, values.shape[-1])
    inner = tuple(range(1, 2 * len(block), 2))
    total = w.sum(axis=inner)
    mean = (v * w[..., None]).sum(axis=inner) / np.maximum(total, 1e-30)[..., None]
    return mean, total


def trusted_arrows(points, velocity, weight, block, keep=0.05):
    """Pooled arrows: one per block, kept when its trust is at least `keep` of the best
    block and its speed below the aliasing limit (a faster reading has wrapped)."""
    pooled, total = pool(velocity, weight, block)
    centres, _ = pool(points, np.ones(weight.shape), block)
    kept = (total >= keep * total.max()) & (
        np.linalg.norm(pooled, axis=-1) < NYQUIST_VELOCITY
    )
    return centres[kept], pooled[kept]


def vessel_frame():
    """Unit vectors along the vessel (u), across it horizontally (side), and across it
    toward depth (w): the axes of the longitudinal and cross-sectional cuts."""
    u = FLOW_DIRECTION
    side = unit(np.cross(u, [0.0, 0.0, 1.0]))
    return u, side, np.cross(side, u)


def sample(volume, axes, points):
    """Linear interpolation of a voxel volume (Nx, Ny, Nz[, k]) at arbitrary points (mm)."""
    grid = [np.asarray(a) for a in axes.values()]
    index = [(points[..., k] - g[0]) / (g[1] - g[0]) for k, g in enumerate(grid)]
    if volume.ndim == 3:
        return map_coordinates(volume, index, order=1, cval=np.nan)
    return np.stack(
        [sample(volume[..., k], axes, points) for k in range(volume.shape[-1])], -1
    )


def flow_figures(velocity, flow_power, residual, voxels, axes, design):
    """Figures of one design's vector-flow estimate, cut along the vessel.

    Returns the 2-D figure (a longitudinal cut with trust-pooled arrows, the lumen seen
    end-on, and the velocity profile across it) and a function that builds the 3-D
    scene, with or without the probe.
    """
    weight = trust(flow_power, residual)
    power_db = 10 * np.log10(flow_power / flow_power.max() + 1e-6)
    u, side, w = vessel_frame()
    step = GRID_MM["dz"]

    # Longitudinal cut: the plane holding the vessel axis and the depth direction.
    s = np.arange(-VESSEL_LENGTH_MM / 2 - 6, VESSEL_LENGTH_MM / 2 + 6, step)
    t = np.arange(-VESSEL_RADIUS_MM - 6, VESSEL_RADIUS_MM + 6, step)
    plane = VESSEL_CENTER_MM + s[:, None, None] * u + t[None, :, None] * w
    block = int(round(POOL_MM / step))
    centres, arrows = trusted_arrows(
        plane,
        sample(velocity, axes, plane),
        np.nan_to_num(sample(weight, axes, plane)),
        (block, block),
    )
    truth = true_velocity(centres)

    # End-on view: flow is the same all along a straight tube, so cuts across it are
    # averaged (trust-weighted) over its central 30 mm to beat down speckle.
    a = np.arange(-VESSEL_RADIUS_MM - 3, VESSEL_RADIUS_MM + 3 + step, step)
    offsets = np.arange(-15.0, 15.0 + 1e-9, 1.0)
    cuts = (
        VESSEL_CENTER_MM
        + offsets[:, None, None, None] * u
        + a[None, :, None, None] * side
        + a[None, None, :, None] * w
    )
    through = sample(velocity, axes, cuts) @ u
    cut_weight = np.nan_to_num(sample(weight, axes, cuts))
    lumen = np.sum(np.nan_to_num(through) * cut_weight, 0) / np.maximum(
        cut_weight.sum(0), 1e-30
    )
    centre = len(a) // 2
    poiseuille = PEAK_VELOCITY * np.clip(1 - (a / VESSEL_RADIUS_MM) ** 2, 0, None)

    fig = plt.figure(figsize=(13, 8.5), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.15])
    along = top.subplots()
    along.imshow(
        np.nan_to_num(sample(power_db, axes, plane), nan=-60).T,
        extent=[s[0], s[-1], t[-1], t[0]],
        cmap="gray",
        vmin=-30,
        vmax=0,
        aspect="equal",
    )
    for edge in (-VESSEL_RADIUS_MM, VESSEL_RADIUS_MM):
        along.axhline(edge, color="#9aa4b2", ls="--", lw=1)
    in_plane = np.stack(
        [(centres - VESSEL_CENTER_MM) @ u, (centres - VESSEL_CENTER_MM) @ w]
    )
    for field, color, label in [
        (truth, "white", "true"),
        (arrows, "tab:orange", "estimated"),
    ]:
        along.quiver(
            *in_plane,
            field @ u,
            field @ w,
            color=color,
            angles="xy",
            scale_units="xy",
            scale=PEAK_VELOCITY / POOL_MM,
            width=0.003,
            label=label,
        )
    along.set(
        title=f"Along the vessel: power Doppler and {POOL_MM:.0f} mm trust-pooled "
        "vectors (in-plane part)",
        xlabel="along the vessel (mm)",
        ylabel="across, toward depth (mm)",
    )
    along.legend(loc="lower right", ncols=2)

    end_on, profile = bottom.subplots(1, 2, width_ratios=[1, 1.3])
    image = end_on.imshow(
        lumen.T,
        extent=[a[0], a[-1], a[-1], a[0]],
        cmap="jet",
        vmin=0,
        vmax=PEAK_VELOCITY,
    )
    end_on.add_patch(plt.Circle((0, 0), VESSEL_RADIUS_MM, fill=False, color="white"))
    end_on.set(
        title="Lumen seen end-on: speed along the vessel",
        xlabel="across, horizontal (mm)",
        ylabel="across, toward depth (mm)",
    )
    bottom.colorbar(image, ax=end_on, label="m/s", shrink=0.8)
    profile.plot(a, poiseuille, color="#191919", lw=2, label="true (Poiseuille)")
    profile.plot(a, lumen[:, centre], color="#257de0", label="estimated, horizontal")
    profile.plot(a, lumen[centre, :], color="#f47230", label="estimated, depth-wise")
    profile.set(
        title="Profile across the lumen (averaged over 30 mm of tube)",
        xlabel="distance from the vessel axis (mm)",
        ylabel="speed along the vessel (m/s)",
        ylim=(-0.1 * PEAK_VELOCITY, 1.4 * PEAK_VELOCITY),
    )
    profile.legend(frameon=False)
    profile.grid(color="#e6e6e6")
    fig.suptitle(f"Design: {design}", fontsize=13, fontweight="bold")

    block = tuple(int(round(POOL_MM / GRID_MM[k])) for k in ("dx", "dy", "dz"))
    points, vectors = trusted_arrows(voxels, velocity, weight, block)
    arrows3d = pv.PolyData(points)
    arrows3d["velocity"] = vectors
    arrows3d["speed (m/s)"] = np.linalg.norm(vectors, axis=-1)
    vessel = pv.Cylinder(
        VESSEL_CENTER_MM, FLOW_DIRECTION, VESSEL_RADIUS_MM, VESSEL_LENGTH_MM
    )
    box = pv.Box([v for k in "xyz" for v in TISSUE_BOX_MM[k]]).outline()

    def render_flow(with_probe):
        """Trust-pooled vectors seen across the vessel and from above; depth z points down."""
        scene = pv.Plotter(off_screen=SAVE_FIG, window_size=(1100, 850))
        scene.set_background("white")
        scene.add_mesh(box, color="#191919", line_width=2)
        scene.add_mesh(vessel, color="#9aa4b2", opacity=0.18)
        scene.add_mesh(
            arrows3d.glyph(orient="velocity", scale="speed (m/s)", factor=6),
            scalars="speed (m/s)",
            clim=[0, PEAK_VELOCITY],
            cmap="jet",
            scalar_bar_args={
                "title": "estimated speed (m/s)",
                "color": "black",
                "vertical": True,
                "position_x": 0.84,
                "position_y": 0.25,
                "height": 0.5,
            },
        )
        title = (
            f"{design}: {POOL_MM:.0f} mm trust-pooled vectors\n"
            "grey tube = true vessel, black box = simulated phantom"
        )
        if with_probe:
            scene.add_mesh(make_probe(positions).get_mesh(), color="#257de0")
            title += ", blue = 252-cap probe at z = 0"
        scene.add_text(title, font_size=11, color="black")
        scene.show_grid(
            xtitle="x (mm)", ytitle="y (mm)", ztitle="depth z (mm)", color="black"
        )
        scene.camera.focal_point = VESSEL_CENTER_MM
        scene.camera.position = VESSEL_CENTER_MM + 150 * side + [0, 0, -90]
        scene.camera.up = (0, 0, -1)
        scene.reset_camera()
        return scene

    return fig, render_flow


def save_flow_figures(fig, render_flow, suffix=""):
    """Write the 2-D figure and both 3-D views, or show them on screen."""
    if SAVE_FIG:
        fig.savefig(FIG_FOLDER / f"slices{suffix}.png", dpi=130)
        for name, with_probe in [("flow_3d", False), ("flow_3d_with_probe", True)]:
            scene = render_flow(with_probe)
            scene.screenshot(str(FIG_FOLDER / f"{name}{suffix}.png"))
            scene.close()
    else:
        plt.show()
        render_flow(False).show()
        render_flow(True).show()


if __name__ == "__main__":
    rf, coords = RFDataset(RF_FOLDER).load_all()
    frame_events = diverging_transmits(positions)
    velocity, flow_power, residual, voxels, axes = estimate_vectors(
        rf, coords, frame_events, [range(len(frame_events))]
    )
    for name, value in vessel_core_errors(velocity, voxels).items():
        print(f"{name:22s} {np.round(value, 1)}")
    save_flow_figures(
        *flow_figures(
            velocity, flow_power, residual, voxels, axes, "4 central caps, compounded"
        )
    )
