"""
Step 3: fire the three designs and record every cap.

Each emission gets its own phantom (the blood has moved since the previous one), and
every cap records it. `sequence_rf(out_path=...)` saves the RF of each emission as it is
computed, so an interrupted run resumes where it stopped and a finished one is just
read back: steps 4 to 6 call `acquire` and never simulate again. Sizes come from
`settings.py`; the runtime estimate is printed before each design starts.

The figures are a sanity check before any Doppler: the timing of each design, one
beamformed frame, one cap's echo over the packet (still tissue repeats, moving blood
does not), and one voxel's echo followed all the way to a velocity.

    uv run examples/advanced/05_vector_flow_spiral/step3_acquire_rf.py
"""

# %% Setup: the beamformed volume.
import numpy as np

from esdiva.utilities import estimate_sequence_runtime
from settings import MACHINE, VOXEL_MM
from step1_probe_and_phantom import (
    PHANTOM_FOLDER,
    PRF_EMISSION,
    TISSUE_BOX_MM,
    beamform,
    envelope,
    build_phantom,
    diverging_transmits,
    make_simulator,
    probe_at_virtual_sources,
    spiral_positions,
    true_velocity,
)
from step2_design_transmits import DESIGNS, hadamard_coded

positions = spiral_positions()
GRID_MM = {  # the beamformed volume: the simulated phantom box, nothing more
    **{f"{k}_extent": list(TISSUE_BOX_MM[k]) for k in "xyz"},
    "dx": VOXEL_MM,
    "dy": VOXEL_MM,
    "dz": 0.25,  # samples the 0.7 MHz carrier along depth, as the Doppler phase needs
}


# %% Simulate (or read back) every emission of a design (Learn 05, 11).
def acquire(design, print_runtime=False):
    """RF (emissions, caps, samples) of one design, its time axis, and its events
    (one per firing cap, uncoded: what the beamformer needs after decoding)."""
    events = diverging_transmits(positions, design.caps)
    fired = (hadamard_coded(events) if design.coded else events) * design.frames
    scatterers, amplitudes = build_phantom(len(fired))
    simulator = make_simulator(positions)
    if print_runtime:
        estimate_sequence_runtime(
            simulator, scatterers, len(fired), amplitudes=amplitudes
        )
    PHANTOM_FOLDER.mkdir(parents=True, exist_ok=True)
    out_path = PHANTOM_FOLDER / design.folder
    rf, coords = simulator.sequence_rf(scatterers, amplitudes, fired, out_path=out_path)
    return rf, coords, events


def frame_coords(coords, emissions):
    """Time axis of a subset of emissions."""
    return {"dt": coords["dt"], "t0_per_event": coords["t0_per_event"][emissions]}


# %% The sanity-check figures, on the 4-central-caps design.
def one_frame_bmode(rf, coords, events):
    """B-mode (dB) of the first frame in the y = 0 plane, with its x and z axes."""
    n = len(events)
    slab = {**GRID_MM, "y_extent": [-0.5, 0.5]}
    probe = probe_at_virtual_sources(positions)
    volume, axes = beamform(rf[:n], frame_coords(coords, range(n)), events, probe, slab)
    bmode = envelope(volume, axes)[:, 0]
    return 20 * np.log10(bmode / bmode.max() + 1e-6), axes["x_mm"], axes["z_mm"]


def one_cap_over_frames(rf, coords, events):
    """The first firing cap's own echo, 55-75 us, in every frame: (t_us, traces)."""
    n = len(events)
    channel = events[0]["apodization"].argmax()  # the firing cap listens too
    t_us = np.arange(55, 75, 0.05)
    samples = coords["dt"] * np.arange(rf.shape[-1])
    traces = [
        np.interp(t_us * 1e-6, t0 + samples, trace)
        for t0, trace in zip(coords["t0_per_event"][::n], rf[::n, channel])
    ]
    return t_us, np.array(traces)


def echo_to_velocity(rf, coords, events):
    """One voxel near the vessel centre through the Doppler chain of step 4."""
    # Imported here: step 4 imports this file, so a top-level import would loop.
    from step4_doppler_and_receive import (
        beamform_frames,
        mean_path_direction,
        to_iq,
        voxel_positions,
    )

    # The voxel with the strongest moving echo, in a small box at the vessel centre.
    n, every_cap = len(events), np.ones(len(positions), bool)
    near_centre = {**GRID_MM, "x_extent": [-1, 1], "y_extent": [-1, 1]}
    near_centre["z_extent"] = [48, 52]
    frames, axes = beamform_frames(rf, coords, events, range(n), grid_mm=near_centre)
    raw, echo_frequency = to_iq(frames)
    blood = raw - raw.mean(axis=0)
    best = np.unravel_index(
        np.argmax(np.mean(np.abs(blood) ** 2, axis=0)), blood.shape[1:]
    )
    voxel = voxel_positions(axes)[best]
    direction = mean_path_direction(voxel, events, every_cap)
    truth = float(direction @ true_velocity(voxel))

    # Its RF on a 3 mm depth line, frame after frame.
    x, y, z = voxel
    line = {"x_extent": [x, x + 0.5], "y_extent": [y, y + 0.5]}
    line |= {"z_extent": [z - 1.5, z + 1.5], "dx": 1.0, "dy": 1.0, "dz": 0.01}
    traces, line_axes = beamform_frames(rf, coords, events, range(n), grid_mm=line)
    return (
        line_axes["z_mm"],
        traces[:, 0, 0].real,  # Real part of beamformed IQ = beamformed RF.
        blood[(slice(None), *best)],
        PRF_EMISSION / n,
        echo_frequency,
        truth,
    )


# %% Run: acquire the three designs, then the sanity checks.
if __name__ == "__main__":
    from figures import save, step3_figure, step3_velocity_figure

    print(f"Settings for the {MACHINE}")
    for name, design in DESIGNS.items():
        print(f"\n{name}: {len(design.caps)} caps x {design.frames} frames")
        rf, coords, events = acquire(design, print_runtime=True)
        print(f"RF {rf.shape} (emissions, caps, samples)")

    rf, coords, events = acquire(DESIGNS["4 central caps"])
    timeline = {name: (len(d.caps), d.frames) for name, d in DESIGNS.items()}
    bmode = one_frame_bmode(rf, coords, events)
    slow_time = one_cap_over_frames(rf, coords, events)
    save(step3_figure(timeline, bmode, slow_time), "step3_acquisition")
    figure = step3_velocity_figure(*echo_to_velocity(rf, coords, events))
    save(figure, "step3_echo_to_velocity")
