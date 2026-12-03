"""
Step 2: a vessel running in 3-D, with blood that moves between emissions.

A straight vessel, 8 mm wide and 50 mm long, crosses the field at 50 mm depth. It is tilted
65 degrees from the beam, so the whole tube fits a 30 mm depth window (36 to 64 mm), and
turned 30 degrees out of the x axis, so the flow has all three components. Blood
follows a parabolic (Poiseuille) profile: fastest on the axis and still at the wall.
Stationary tissue fills the space around it.

eSDIva has no slow-time clock, so we write the trajectory ourselves: each emission gets
its own scatterer cloud, with the blood advanced by `velocity / PRF` since the last one.

Run it to preview the setup in 3-D:

    uv run examples/advanced/vector_flow_spiral/step2_flow_phantom.py
"""

import numpy as np

from step1_spiral_probe import (
    C,
    FC,
    N_TRANSMITS,
    make_simulator,
    spiral_positions,
)
from settings import PACKET, N_BLOOD, N_TISSUE, PHANTOM_SEEDS

VESSEL_CENTER_MM = np.array([0.0, 0.0, 50.0])
TILT_FROM_BEAM_DEG, TURN_FROM_X_DEG = 65.0, 30.0
VESSEL_RADIUS_MM, VESSEL_LENGTH_MM = 4.0, 50.0
PEAK_VELOCITY = 0.5  # m/s

tilt, turn = np.deg2rad(TILT_FROM_BEAM_DEG), np.deg2rad(TURN_FROM_X_DEG)
FLOW_DIRECTION = np.array(
    [np.sin(tilt) * np.cos(turn), np.sin(tilt) * np.sin(turn), np.cos(tilt)]
)

PRF_EMISSION = 10e3  # under c / (2 * 70 mm) = 11 kHz, the deepest echo's round trip
PRF_DOPPLER = PRF_EMISSION / N_TRANSMITS  # one compound frame per slow-time sample
N_EMISSIONS = N_TRANSMITS * PACKET
NYQUIST_VELOCITY = C * PRF_DOPPLER / (4 * FC)

BLOOD_ECHOGENICITY = 0.3


def _vessel_box(margin_mm=3.0):
    """Smallest axis-aligned box around the tube (axis end points +- radius) plus a margin:
    the simulated phantom, and the volume the beamformer has to image."""
    ends = VESSEL_CENTER_MM + np.outer([-0.5, 0.5], VESSEL_LENGTH_MM * FLOW_DIRECTION)
    # A circle of radius r around an axis u reaches r * sqrt(1 - u_k^2) along axis k.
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


def speed_profile(across_mm, profile="parabolic"):
    """Blood speed (m/s) at a distance from the axis. "parabolic" (Poiseuille) is still
    at the wall; "plug" moves the whole lumen at the peak speed, a control that a blurred
    image cannot flatten further, so it separates blur from a scale error."""
    if profile == "plug":
        return np.full_like(across_mm, PEAK_VELOCITY)
    return PEAK_VELOCITY * (1 - (across_mm / VESSEL_RADIUS_MM) ** 2)


def true_velocity(points_mm, profile="parabolic"):
    """Velocity vector (m/s) at each point; zero outside the lumen."""
    along, across = along_and_across(points_mm)
    inside = (across < VESSEL_RADIUS_MM) & (np.abs(along) < VESSEL_LENGTH_MM / 2)
    speed = speed_profile(across, profile) * inside
    return speed[..., None] * FLOW_DIRECTION


def build_phantom(n_emissions=N_EMISSIONS, seed=PHANTOM_SEEDS[0], profile="parabolic"):
    """Scatterer positions for every emission (n_emissions, N_scat, 3) and amplitudes.

    The seed picks one random realization of the same vessel and tissue; `profile` is
    the flow profile across the lumen (see `speed_profile`).
    """
    rng = np.random.default_rng(seed)

    side = np.cross(FLOW_DIRECTION, [0, 0, 1])
    side /= np.linalg.norm(side)
    up = np.cross(FLOW_DIRECTION, side)
    radius = VESSEL_RADIUS_MM * np.sqrt(rng.uniform(0, 1, N_BLOOD))
    angle = rng.uniform(0, 2 * np.pi, N_BLOOD)
    cross_section = (radius * np.cos(angle))[:, None] * side + (radius * np.sin(angle))[
        :, None
    ] * up
    start = rng.uniform(-VESSEL_LENGTH_MM / 2, VESSEL_LENGTH_MM / 2, N_BLOOD)
    speed_mm_s = 1e3 * speed_profile(radius, profile)

    time_s = np.arange(n_emissions) / PRF_EMISSION
    travelled = start + speed_mm_s * time_s[:, None]
    along = (travelled + VESSEL_LENGTH_MM / 2) % VESSEL_LENGTH_MM - VESSEL_LENGTH_MM / 2
    blood = VESSEL_CENTER_MM + along[..., None] * FLOW_DIRECTION + cross_section

    tissue = np.column_stack([rng.uniform(*TISSUE_BOX_MM[k], N_TISSUE) for k in "xyz"])
    _, across = along_and_across(tissue)
    tissue = tissue[across > VESSEL_RADIUS_MM]

    positions = np.concatenate(
        [np.broadcast_to(tissue, (n_emissions, *tissue.shape)), blood], axis=1
    )
    amplitudes = np.concatenate(
        [
            rng.standard_normal(len(tissue)),
            BLOOD_ECHOGENICITY * rng.standard_normal(N_BLOOD),
        ]
    )
    return positions.astype(np.float32), amplitudes.astype(np.float32)


if __name__ == "__main__":
    print(f"Flow direction {np.round(FLOW_DIRECTION, 2)}, peak {PEAK_VELOCITY} m/s")
    print(
        f"Doppler PRF {PRF_DOPPLER / 1e3:.1f} kHz -> Nyquist {NYQUIST_VELOCITY:.2f} m/s"
    )
    positions, amplitudes = build_phantom()
    print(f"Phantom {positions.shape}: {N_EMISSIONS} emissions x scatterers x xyz")
    make_simulator(spiral_positions()).show(positions, amplitudes, legend=False)
