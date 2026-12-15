"""
Step 1: the probe and the flow phantom.

Question: the multilens probe of Haidour et al. (Nature Communications 2025) puts 252 diverging
caps on an 18 x 14 grid with a 5.48 mm pitch, 3.6 wavelengths at 1 MHz. What does a
point look like through it?

A pitch that large repeats the receive phase pattern in other directions, so every
target gets ghost copies: grating lobes. Here the same 252 caps also go on a
golden-angle spiral over the same area. No spacing repeats, so the ghosts never add up
in phase; their energy spreads into a low, diffuse floor instead.

Each cap is a diverging lens: it radiates as if from a point a few millimetres behind
the surface (its virtual source), so the beamformer listens from that point too.

The phantom: a straight vessel, 8 mm wide and 50 mm long, centred at 50 mm depth,
tilted 65 degrees from the beam and turned 30 degrees out of the x axis, so the flow
has all three components. Blood follows a parabolic (Poiseuille) profile, still tissue
fills the space around it. eSDIva has no slow-time clock, so we write the trajectory:
each emission gets its own scatterer cloud, the blood moved by `velocity / PRF` since
the previous emission.

    uv run examples/advanced/05_vector_flow_spiral/step1_probe_and_phantom.py
"""

# %% Setup: the cap of study 4 and the study constants.
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).parents[1] / "04_multilens"))
from step1_element_fit import TARGET_HALF_DEG, optimized_aspheric  # noqa: E402

from esdiva.beamforming import RF2IQ, das_volume  # noqa: E402
from esdiva.reception import Reception  # noqa: E402
from esdiva.transducers import CustomTransducer  # noqa: E402
from settings import CAP_SUBDIVISION, N_BLOOD, N_TISSUE, OUT, PHANTOM_SEEDS  # noqa: E402

# Medium and sampling.
C, FC, FS = 1540.0, 1e6, 20e6

# The probe: 252 caps, on the grid of the paper or on a spiral of the same area.
N_CAPS = 252
GRID_SHAPE, GRID_PITCH_MM = (18, 14), 5.48
APERTURE_RADIUS_MM = np.sqrt(GRID_SHAPE[0] * GRID_SHAPE[1] / np.pi) * GRID_PITCH_MM
cap = optimized_aspheric(no_sub_diameter=CAP_SUBDIVISION)
VIRTUAL_SOURCE_DEPTH_MM = float(cap.virtual_source_m[2]) * 1e3  # negative: behind
CAP_BEAM_HALF_ANGLE_DEG = TARGET_HALF_DEG  # -6 dB, measured by Haidour et al.

# The phantom: a tilted tube with Poiseuille flow, in still tissue.
VESSEL_CENTER_MM = np.array([0.0, 0.0, 50.0])
VESSEL_RADIUS_MM, VESSEL_LENGTH_MM = 4.0, 50.0
PEAK_VELOCITY = 0.5  # m/s
tilt, turn = np.deg2rad(65.0), np.deg2rad(30.0)
FLOW_DIRECTION = np.array(
    [np.sin(tilt) * np.cos(turn), np.sin(tilt) * np.sin(turn), np.cos(tilt)]
)
PRF_EMISSION = 10e3  # under c / (2 x 70 mm) = 11 kHz, the deepest echo's round trip
BLOOD_ECHOGENICITY = 0.3
PHANTOM_FOLDER = OUT / f"phantom_{PHANTOM_SEEDS[0]}"


def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


# %% The probe: 252 caps on a grid or on a spiral (application sparse_spiral_array).
def spiral_positions():
    """Golden-angle (Vogel) spiral: the same area per cap, no repeated spacing."""
    k = np.arange(N_CAPS)
    radius = APERTURE_RADIUS_MM * np.sqrt((k + 0.5) / N_CAPS)
    angle = k * np.pi * (3 - np.sqrt(5))
    return np.column_stack([radius * np.cos(angle), radius * np.sin(angle), 0 * k])


def grid_positions():
    x = (np.arange(GRID_SHAPE[0]) - (GRID_SHAPE[0] - 1) / 2) * GRID_PITCH_MM
    y = (np.arange(GRID_SHAPE[1]) - (GRID_SHAPE[1] - 1) / 2) * GRID_PITCH_MM
    gx, gy = np.meshgrid(x, y)
    return np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])


def make_probe(positions):
    return CustomTransducer([cap] * len(positions), positions, frequency_Hz=FC)


def make_simulator(positions):
    """Separate TX and RX probes, so a cap that does not fire still listens.
    Drive and each cap's impulse response: a two-cycle Hanning burst at FC."""
    t = np.arange(0, 2 / FC, 1 / FS)
    burst = (np.sin(2 * np.pi * FC * t) * np.hanning(len(t))).astype(np.float32)
    tx, rx = make_probe(positions), make_probe(positions)
    tx.impulse_response = rx.impulse_response = burst
    return Reception(tx, rx, fs=FS, c=C, excitation=burst, verbose=False)


def central_caps(positions, count=4):
    return np.argsort(np.hypot(positions[:, 0], positions[:, 1]))[:count]


def diverging_transmits(positions, firing_caps=None):
    """One emission per firing cap (default: the 4 central ones), no delays: the wave
    diverges from that cap's virtual source."""
    if firing_caps is None:
        firing_caps = central_caps(positions)
    events = []
    for element in firing_caps:
        apodization = np.zeros(len(positions), np.float32)
        apodization[element] = 1.0
        source = positions[element] + [0, 0, VIRTUAL_SOURCE_DEPTH_MM]
        events.append(
            {
                "delays": np.zeros(len(positions), np.float32),
                "apodization": apodization,
                "virtual_source_mm": source,
            }
        )
    return events


def probe_at_virtual_sources(positions):
    """The probe as the beamformer hears it: every cap moved back to its virtual source."""
    shift = np.eye(4)
    shift[2, 3] = VIRTUAL_SOURCE_DEPTH_MM
    probe = make_probe(positions)
    probe.transform(shift)
    return probe


def envelope(volume, axes):
    """Envelope of a beamformed RF volume, depth on the last axis: |RF2IQ| along depth
    (Learn 06, 09). One depth step dz is a round trip, so fs = c / (2·dz)."""
    z_m = axes["z_mm"] * 1e-3
    fs_depth = C / (2 * (z_m[1] - z_m[0]))
    numtaps = min(31, (len(z_m) - 1) // 3) // 2 * 2 - 1  # Short volumes: short filter.
    return np.abs(RF2IQ(volume, fs_depth, FC, t0=2 * z_m[0] / C, numtaps=numtaps))


def beamform(rf, coords, events, probe, grid_mm, listening=None):
    """Delay-and-sum, events coherently compounded; `listening` masks the receivers.
    Listening from |z_vs| behind adds a constant round trip, removed by `t_offset_s`."""
    if listening is not None:
        rf = rf * listening[None, :, None]
    return das_volume(
        rf,
        coords,
        events,
        probe,
        grid_mm,
        c=C,
        fnum=0.2,  # every cap hears every voxel
        rx_apodization="rect",
        t_offset_s=2 * VIRTUAL_SOURCE_DEPTH_MM * 1e-3 / C,
    )


# %% The phantom: a tilted vessel with Poiseuille flow (moving scatterers, Learn 11).
def vessel_frame():
    """Unit vectors along the vessel (u), across it horizontally (side), and across it
    toward depth (w)."""
    side = unit(np.cross(FLOW_DIRECTION, [0.0, 0.0, 1.0]))
    return FLOW_DIRECTION, side, np.cross(side, FLOW_DIRECTION)


def _vessel_box(margin_mm=3.0):
    """Smallest axis-aligned box around the tube plus a margin: the simulated tissue,
    and the volume the beamformer images."""
    ends = VESSEL_CENTER_MM + np.outer([-0.5, 0.5], VESSEL_LENGTH_MM * FLOW_DIRECTION)
    # A circle of radius r around an axis u reaches r sqrt(1 - u_k^2) along axis k.
    reach = VESSEL_RADIUS_MM * np.sqrt(1 - FLOW_DIRECTION**2) + margin_mm
    low, high = ends.min(axis=0) - reach, ends.max(axis=0) + reach
    return {k: (float(lo), float(hi)) for k, lo, hi in zip("xyz", low, high)}


TISSUE_BOX_MM = _vessel_box()


def along_and_across(points_mm):
    """Distance of each point along the vessel axis, and away from it."""
    offset = points_mm - VESSEL_CENTER_MM
    along = offset @ FLOW_DIRECTION
    across = np.linalg.norm(offset - along[..., None] * FLOW_DIRECTION, axis=-1)
    return along, across


def wrap_along(along_mm):
    """Blood leaving one end of the tube comes back in at the other: the tube stays full."""
    return (along_mm + VESSEL_LENGTH_MM / 2) % VESSEL_LENGTH_MM - VESSEL_LENGTH_MM / 2


def true_velocity(points_mm):
    """Poiseuille velocity vector (m/s) at each point; zero outside the lumen."""
    along, across = along_and_across(points_mm)
    inside = (across < VESSEL_RADIUS_MM) & (np.abs(along) < VESSEL_LENGTH_MM / 2)
    speed = PEAK_VELOCITY * (1 - (across / VESSEL_RADIUS_MM) ** 2) * inside
    return speed[..., None] * FLOW_DIRECTION


def build_phantom(n_emissions, seed=PHANTOM_SEEDS[0]):
    """Scatterer positions for every emission (n_emissions, N_scat, 3), and amplitudes.
    Tissue keeps its place; blood moves on by velocity / PRF between emissions."""
    rng = np.random.default_rng(seed)
    _, side, w = vessel_frame()

    # Blood: a uniform disc across the tube, each scatterer at its Poiseuille speed.
    radius = VESSEL_RADIUS_MM * np.sqrt(rng.uniform(0, 1, N_BLOOD))
    angle = rng.uniform(0, 2 * np.pi, N_BLOOD)
    across = (radius * np.cos(angle))[:, None] * side
    across = across + (radius * np.sin(angle))[:, None] * -w
    start = rng.uniform(-VESSEL_LENGTH_MM / 2, VESSEL_LENGTH_MM / 2, N_BLOOD)
    speed_mm_s = 1e3 * (PEAK_VELOCITY * (1 - (radius / VESSEL_RADIUS_MM) ** 2))

    # Where each blood scatterer is at each emission.
    time_s = np.arange(n_emissions) / PRF_EMISSION
    along = wrap_along(start + speed_mm_s * time_s[:, None])
    blood = VESSEL_CENTER_MM + along[..., None] * FLOW_DIRECTION + across

    # Tissue: uniform in the box, outside the lumen.
    tissue = np.column_stack([rng.uniform(*TISSUE_BOX_MM[k], N_TISSUE) for k in "xyz"])
    tissue = tissue[along_and_across(tissue)[1] > VESSEL_RADIUS_MM]

    still = np.broadcast_to(tissue, (n_emissions, *tissue.shape))
    positions = np.concatenate([still, blood], axis=1)
    amplitudes = np.concatenate(
        [
            rng.standard_normal(len(tissue)),
            BLOOD_ECHOGENICITY * rng.standard_normal(N_BLOOD),
        ]
    )
    return positions.astype(np.float32), amplitudes.astype(np.float32)


# %% Run: how a point looks through each probe, and the phantom.
def point_seen_from_above(positions):
    """Envelope (dB) of a point at 50 mm, max over a 6 mm slab, seen from above."""
    point = np.array([[0.0, 0.0, 50.0]], np.float32)
    plane = {"x_extent": [-40, 40], "y_extent": [-40, 40], "z_extent": [47, 53]}
    plane |= {"dx": 0.5, "dy": 0.5, "dz": 0.2}
    events = diverging_transmits(positions)
    rf, coords = make_simulator(positions).sequence_rf(point, [1.0], events)
    probe = probe_at_virtual_sources(positions)
    volume, axes = beamform(rf, coords, events, probe, plane)
    top = envelope(volume, axes).max(axis=2)
    return 20 * np.log10(top / top.max() + 1e-6), axes


if __name__ == "__main__":
    from figures import save, step1_figure

    spiral = spiral_positions()
    spacing = np.linalg.norm(spiral[:, None] - spiral[None], axis=-1)
    np.fill_diagonal(spacing, np.inf)
    print(f"{N_CAPS} caps on a spiral of radius {APERTURE_RADIUS_MM:.1f} mm")
    print(f"closest caps {spacing.min():.2f} mm apart, cap {cap.diameter * 1e3:.2f} mm")
    print(f"virtual source {-VIRTUAL_SOURCE_DEPTH_MM:.2f} mm behind each cap")

    images = {}
    images["grid 18 x 14"], axes = point_seen_from_above(grid_positions())
    images["spiral"], axes = point_seen_from_above(spiral)

    scatterers, _ = build_phantom(1)
    print(f"phantom: {scatterers.shape[1]} scatterers, flow {FLOW_DIRECTION.round(2)}")
    save(step1_figure(images, axes, spiral, scatterers[0]), "step1_probe_and_phantom")
