"""
Step 4: from several Doppler projections to one 3-D velocity vector.

A Doppler measurement sees only how fast the round-trip path changes. The wave leaves the
transmit source along a_tx and comes back to the receiver along a_rx, so one measurement
gives one projection of the velocity:

    v_measured = v . (a_tx + a_rx) / 2

Listen with five groups of caps (the centre of the spiral and four outer petals) and each
group looks at the vessel from a different angle. Five projections of one vector, three
unknowns: a least-squares fit per voxel returns (vx, vy, vz).

    uv run examples/advanced/vector_flow_spiral/step4_vector_flow.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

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

GRID_MM = {
    "x_extent": [-16, 16],
    "y_extent": [-10, 10],
    "z_extent": [38, 62],
    "dx": VOXEL_MM,
    "dy": VOXEL_MM,
    "dz": 0.25,  # samples the carrier along depth, as the Doppler phase needs
}
DEPTH_SAMPLING_HZ = C / (2 * GRID_MM["dz"] * 1e-3)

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

    Every pair gives one Doppler projection along (a_tx + a_rx)/2.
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
    return velocity, np.sum(power, axis=0), voxels, axes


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


if __name__ == "__main__":
    rf, coords = RFDataset(RF_FOLDER).load_all()
    frame_events = diverging_transmits(positions)
    velocity, flow_power, voxels, axes = estimate_vectors(
        rf, coords, frame_events, [range(len(frame_events))]
    )
    for name, value in vessel_core_errors(velocity, voxels).items():
        print(f"{name:22s} {np.round(value, 1)}")

    truth = true_velocity(voxels)
    x, y, z = axes["x_mm"], axes["y_mm"], axes["z_mm"]
    iy = np.argmin(np.abs(y - VESSEL_CENTER_MM[1]))
    iz = np.argmin(np.abs(z - VESSEL_CENTER_MM[2]))
    power_db = 10 * np.log10(flow_power / flow_power.max() + 1e-6)
    estimated_speed = np.linalg.norm(velocity, axis=-1)
    believable = (flow_power > 0.05 * flow_power.max()) & (
        estimated_speed < NYQUIST_VELOCITY
    )
    shown = believable & (np.arange(len(z)) % 4 == 0)

    fig, (side_view, top_view) = plt.subplots(
        1, 2, figsize=(12, 5), constrained_layout=True
    )
    side_view.imshow(
        power_db[:, iy, :].T, extent=[x[0], x[-1], z[-1], z[0]], cmap="gray", vmin=-30
    )
    ix, jz = np.nonzero(shown[:, iy, :])
    for field, color, label in [
        (truth, "white", "true"),
        (velocity, "tab:orange", "estimated"),
    ]:
        side_view.quiver(
            x[ix],
            z[jz],
            field[ix, iy, jz, 0],
            field[ix, iy, jz, 2],
            color=color,
            angles="xy",
            label=label,
        )
    side_view.set(title="Side view (y = 0): vx, vz", xlabel="x (mm)", ylabel="z (mm)")
    side_view.legend(loc="lower right")

    top_view.imshow(
        power_db[:, :, iz].T,
        extent=[x[0], x[-1], y[0], y[-1]],
        origin="lower",
        cmap="gray",
        vmin=-30,
    )
    ix, jy = np.nonzero(believable[:, :, iz])
    for field, color in [(truth, "white"), (velocity, "tab:orange")]:
        top_view.quiver(
            x[ix],
            y[jy],
            field[ix, jy, iz, 0],
            field[ix, jy, iz, 1],
            color=color,
            angles="xy",
        )
    top_view.set(
        title=f"Top view (z = {z[iz]:.0f} mm): vx, vy",
        xlabel="x (mm)",
        ylabel="y (mm)",
    )

    arrows = pv.PolyData(voxels[shown])
    arrows["velocity"] = velocity[shown]
    arrows["speed (m/s)"] = estimated_speed[shown]
    vessel = pv.Cylinder(
        VESSEL_CENTER_MM, FLOW_DIRECTION, VESSEL_RADIUS_MM, VESSEL_LENGTH_MM
    )

    def render_flow(with_probe):
        """Estimated vectors seen across the vessel and from above; depth z points down."""
        scene = pv.Plotter(off_screen=SAVE_FIG, window_size=(1100, 850))
        scene.set_background("white")
        scene.add_mesh(vessel, color="#9aa4b2", opacity=0.18)
        scene.add_mesh(
            arrows.glyph(orient="velocity", scale="speed (m/s)", factor=6),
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
        title = "3-D vector flow: arrows = estimated velocity, grey tube = true vessel"
        if with_probe:
            scene.add_mesh(make_probe(positions).get_mesh(), color="#257de0")
            title += ",\nblue = the 252-cap spiral probe at z = 0"
        scene.add_text(title, font_size=11, color="black")
        scene.show_grid(
            xtitle="x (mm)", ytitle="y (mm)", ztitle="depth z (mm)", color="black"
        )
        across_vessel = np.cross(FLOW_DIRECTION, [0, 0, 1])
        across_vessel /= np.linalg.norm(across_vessel)
        scene.camera.focal_point = VESSEL_CENTER_MM
        scene.camera.position = VESSEL_CENTER_MM + 150 * across_vessel + [0, 0, -90]
        scene.camera.up = (0, 0, -1)
        scene.reset_camera()
        return scene

    if SAVE_FIG:
        fig.savefig(FIG_FOLDER / "slices.png", dpi=130)
        for name, with_probe in [("flow_3d", False), ("flow_3d_with_probe", True)]:
            scene = render_flow(with_probe)
            scene.screenshot(str(FIG_FOLDER / f"{name}.png"))
            scene.close()
    else:
        plt.show()
        render_flow(False).show()
        render_flow(True).show()
