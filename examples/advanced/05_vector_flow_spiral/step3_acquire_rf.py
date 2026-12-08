"""
Step 3: fire the three designs and record every cap.

Each emission gets its own phantom (the blood has moved since the previous one), and
every cap records it. `sequence_rf(out_path=...)` saves the RF of each emission as it is
computed, so an interrupted run resumes where it stopped and a finished one is just
read back: steps 4 to 6 call `acquire` and never simulate again. Sizes come from
`settings.py`; the runtime estimate is printed before each design starts.

The figure is a sanity check before any Doppler: the timing of each design, one
beamformed frame, and one cap's echo over the packet, where still tissue repeats
and moving blood does not.

    uv run examples/advanced/05_vector_flow_spiral/step3_acquire_rf.py
"""

# %% Setup: the beamformed volume.
import numpy as np
from scipy.signal import hilbert

from esdiva.utilities import estimate_sequence_runtime
from settings import MACHINE, VOXEL_MM
from step1_probe_and_phantom import (
    PHANTOM_FOLDER,
    TISSUE_BOX_MM,
    beamform,
    build_phantom,
    diverging_transmits,
    listening_probe,
    make_simulator,
    spiral_positions,
)
from step2_design_transmits import DESIGNS, hadamard_coded

positions = spiral_positions()
GRID_MM = {  # the beamformed volume: the simulated phantom box, nothing more
    **{f"{k}_extent": list(TISSUE_BOX_MM[k]) for k in "xyz"},
    "dx": VOXEL_MM,
    "dy": VOXEL_MM,
    "dz": 0.25,  # samples the 0.7 MHz carrier along depth, as the Doppler phase needs
}


# %% Simulate (or read back) every emission of a design.
def acquire(design, estimate=False):
    """RF (emissions, caps, samples) of one design, its time axis, and its events
    (one per firing cap, uncoded: what the beamformer needs after decoding)."""
    events = diverging_transmits(positions, design.caps)
    fired = (hadamard_coded(events) if design.coded else events) * design.frames
    scatterers, amplitudes = build_phantom(len(fired))
    simulator = make_simulator(positions)
    if estimate:
        estimate_sequence_runtime(
            simulator, scatterers, len(fired), amplitudes=amplitudes
        )
    PHANTOM_FOLDER.mkdir(parents=True, exist_ok=True)
    rf, coords = simulator.sequence_rf(
        scatterers, amplitudes, fired, out_path=PHANTOM_FOLDER / design.folder
    )
    return rf, coords, events


def frame_coords(coords, emissions):
    """Time axis of a subset of emissions."""
    return {"dt": coords["dt"], "t0_per_event": coords["t0_per_event"][emissions]}


# %% Run: acquire the three designs, then follow one echo to a velocity.
if __name__ == "__main__":
    from helpers import save, step3_figure

    print(f"Settings for the {MACHINE}")
    for name, design in DESIGNS.items():
        print(f"\n{name}: {len(design.caps)} caps x {design.frames} frames")
        rf, coords, events = acquire(design, estimate=True)
        print(
            f"RF {rf.shape} (emissions, caps, samples) in {PHANTOM_FOLDER / design.folder}"
        )

    rf, coords, events = acquire(DESIGNS["4 central caps"])
    n = len(events)
    slab = {**GRID_MM, "y_extent": [-0.5, 0.5]}
    volume, axes = beamform(
        rf[:n], frame_coords(coords, range(n)), events, listening_probe(positions), slab
    )
    envelope = np.abs(hilbert(volume, axis=-1))[:, 0]
    bmode = (
        20 * np.log10(envelope / envelope.max() + 1e-6),
        axes["x_mm"],
        axes["z_mm"],
    )

    channel = events[0]["apodization"].argmax()  # the first firing cap listens too
    t0 = coords["t0_per_event"][::n]
    t_us = np.arange(55, 75, 0.05)
    traces = np.array(
        [
            np.interp(t_us * 1e-6, t + coords["dt"] * np.arange(rf.shape[-1]), trace)
            for t, trace in zip(t0, rf[::n, channel])
        ]
    )
    timeline = {name: (len(d.caps), d.frames) for name, d in DESIGNS.items()}
    save(step3_figure(timeline, bmode, (t_us, traces)), "step3_acquisition")

    # One voxel near the vessel centre, through the Doppler chain of step 4.
    from helpers import step3_velocity_figure
    from step1_probe_and_phantom import PRF_EMISSION, true_velocity
    from step4_doppler_and_receive import doppler_iq, mean_path_direction

    near_centre = {**GRID_MM, "x_extent": [-1, 1], "y_extent": [-1, 1]}
    near_centre["z_extent"] = [48, 52]
    group = range(n)
    raw, echo_frequency, voxels, _ = doppler_iq(
        rf, coords, events, group, grid_mm=near_centre, remove_tissue=False
    )
    blood = raw - raw.mean(axis=0)
    best = np.unravel_index(
        np.argmax(np.mean(np.abs(blood) ** 2, axis=0)), blood.shape[1:]
    )
    direction = mean_path_direction(voxels[best], events, np.ones(len(positions), bool))
    truth = float(direction @ true_velocity(voxels[best]))
    x, y, z = voxels[best]
    line = {
        "x_extent": [x, x + 0.5],
        "y_extent": [y, y + 0.5],
        "z_extent": [z - 1.5, z + 1.5],
    }
    line |= {"dx": 1.0, "dy": 1.0, "dz": 0.01}
    traces = []
    for frame in range(len(rf) // n):
        emissions = range(frame * n, (frame + 1) * n)
        volume, line_axes = beamform(
            rf[emissions],
            frame_coords(coords, emissions),
            events,
            listening_probe(positions),
            line,
        )
        traces.append(volume[0, 0])
    figure = step3_velocity_figure(
        line_axes["z_mm"],
        np.array(traces),
        blood[(slice(None), *best)],
        PRF_EMISSION / n,
        echo_frequency,
        truth,
    )
    save(figure, "step3_echo_to_velocity")
