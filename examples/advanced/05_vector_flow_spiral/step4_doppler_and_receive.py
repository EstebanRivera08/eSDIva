"""
Step 4: from Doppler projections to one 3-D velocity vector.

Question 1: what do the full aperture and Kasai measure?
Each frame is beamformed into a volume and demodulated to IQ. The clutter filter
subtracts each voxel's mean over the packet: still tissue returns the same echo in
every frame and goes, moving blood stays. Kasai's estimator (Kasai et al., IEEE Trans.
Sonics Ultrason. 1985) then reads the phase the echo turns between frames: a scatterer
moving at v along the projection direction d = (a_tx + a_rx) / 2 shortens the round
trip by 2 v / PRF, turning the phase by 4 pi f v / (c PRF). R(1), the sum over the
packet of frame n+1 times conj(frame n), averages that turn; its angle gives v. With
every cap listening, a_rx points up toward the probe centre, so d is nearly the depth
axis: the full aperture measures one component, roughly the axial one.

Question 2: how do we get the other components?
Listen with groups of caps that look from different angles: the centre and four outer
petals. Each group gives its own projection, five projections of one vector with three
unknowns. A least-squares fit per voxel returns (vx, vy, vz), each projection weighted
by its blood echo power (the multi-angle estimator of Yiu & Yu, IEEE TUFFC 2016).

Each projection's direction can come from the mean path, (a_tx + a_rx) / 2 from the
geometry, or from the k shift measured in the image itself: the Doppler phase turns by k . dr when the blood moves dr, k being the
image's local spatial frequency. k is measured as the phase step between neighbouring
voxels, the spatial twin of Kasai's R(1) (Loupas et al., IEEE TUFFC 1995, along depth;
here along all three axes). Step 5 compares the two.

Receiver noise: white noise on every channel, set so that the blood stands 20 dB above
it in the 4-central-caps image. One level for every design: noise belongs to the
amplifier, not to the sequence.

    uv run examples/advanced/05_vector_flow_spiral/step4_doppler_and_receive.py
"""

# %% Setup.
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from settings import PACKET
from step1_probe_and_phantom import (
    APERTURE_RADIUS_MM,
    PEAK_VELOCITY,
    PRF_EMISSION,
    C,
    beamform,
    listening_probe,
    spiral_positions,
    true_velocity,
)
from step3_acquire_rf import GRID_MM, frame_coords

sys.path.append(str(Path(__file__).parents[1] / "03_flow_doppler"))
from doppler_tools import echo_center_frequency, rf2iq  # noqa: E402

DEPTH_SAMPLING_HZ = C / (2 * GRID_MM["dz"] * 1e-3)  # a depth sample is a round trip
BLOOD_SNR_DB = 20.0
positions = spiral_positions()
probe = listening_probe(positions)
radius = np.hypot(positions[:, 0], positions[:, 1])
azimuth = np.degrees(np.arctan2(positions[:, 1], positions[:, 0]))


# %% Receive groups: the centre and the petals.
def petals(sectors=4, width_deg=90):
    """Receive groups: the centre disc, then `sectors` outer sectors of `width_deg`
    centred every 360 / sectors degrees (they overlap when wider than that)."""
    outer = radius > APERTURE_RADIUS_MM / 2
    masks = [~outer]
    for centre in np.arange(sectors) * 360 / sectors:
        offset = (azimuth - centre + 180) % 360 - 180
        masks.append(outer & (np.abs(offset) < width_deg / 2))
    return masks


# %% Doppler: beamform each frame, then Kasai.
def doppler_iq(
    rf,
    coords,
    frame_events,
    group,
    listening=None,
    echo_frequency=None,
    grid_mm=GRID_MM,
    remove_tissue=True,
):
    """Clutter-filtered IQ (frames, x, y, z) of the caps in `group`, coherently compounded, heard by
    `listening`; also the echo frequency, the voxel positions and the grid axes.

    The echo frequency is measured on the beamformed frames unless given: the
    aperture and the beamformer lower it below the 1 MHz drive, and velocity scales as
    1/f. The clutter filter removes each voxel's mean over every PACKET frames
    (`remove_tissue=False` keeps the raw IQ, tissue included).
    """
    n = len(frame_events)
    frames = []
    for frame in range(len(rf) // n):
        emissions = [frame * n + i for i in group]
        volume, axes = beamform(
            rf[emissions],
            frame_coords(coords, emissions),
            [frame_events[i] for i in group],
            probe,
            grid_mm,
            listening,
        )
        frames.append(volume)
    frames = np.stack(frames)
    if echo_frequency is None:
        echo_frequency = echo_center_frequency(frames, 1 / DEPTH_SAMPLING_HZ)
    iq = rf2iq(frames, DEPTH_SAMPLING_HZ, echo_frequency)
    if remove_tissue:
        blocks = iq.reshape(-1, PACKET, *iq.shape[1:])
        iq = (blocks - blocks.mean(axis=1, keepdims=True)).reshape(frames.shape)
    voxels = np.stack(np.meshgrid(*axes.values(), indexing="ij"), axis=-1)
    return iq, echo_frequency, voxels, axes


def kasai(iq, prf_doppler, echo_frequency):
    """Projected velocity (m/s) from the angle of R(1), and the blood echo power R(0)."""
    r1 = np.mean(np.conj(iq[:-1]) * iq[1:], axis=0)
    velocity = -C * prf_doppler / (4 * np.pi * echo_frequency) * np.angle(r1)
    return velocity, np.mean(np.abs(iq) ** 2, axis=0)


# %% Projection directions: mean path (geometry) or k shift (image).
def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def mean_path_direction(points, events, listening):
    """(a_tx + a_rx) / 2 from the geometry: a_tx averaged over the compounded sources, a_rx
    over the listening caps (every cap hears every voxel at F-number 0.2)."""
    a_tx = np.mean([unit(points - e["virtual_source_mm"]) for e in events], axis=0)
    total = np.zeros(points.shape)
    for cap in positions[listening]:
        offset = points - cap
        heard = np.hypot(offset[..., 0], offset[..., 1]) <= points[..., 2] / 0.4
        total += heard[..., None] * unit(offset)
    with np.errstate(invalid="ignore"):
        return (a_tx + unit(total)) / 2


def k_shift_direction(iq, echo_frequency, smooth=(3, 3, 9)):
    """The direction a projection reads along, measured in its own image.

    Per axis, the phase step between neighbouring voxels (summed over the frames,
    smoothed over a few voxels) divided by the voxel size gives k (rad/m). Along depth
    the carrier that IQ demodulation removed is added back. d = k c / (4 pi f).
    """
    step_m = 1e-3 * np.array([GRID_MM[k] for k in ("dx", "dy", "dz")])
    k = []
    for axis in range(3):
        ahead, behind = [slice(None)] * 4, [slice(None)] * 4
        ahead[axis + 1], behind[axis + 1] = slice(1, None), slice(None, -1)
        product = np.sum(iq[tuple(ahead)] * np.conj(iq[tuple(behind)]), axis=0)
        product = np.pad(product, [(0, int(a == axis)) for a in range(3)], mode="edge")
        product = uniform_filter(product.real, smooth) + 1j * uniform_filter(
            product.imag, smooth
        )
        k.append(np.angle(product) / step_m[axis])
    k[2] = k[2] + 4 * np.pi * echo_frequency / C
    return np.stack(k, axis=-1) * C / (4 * np.pi * echo_frequency)


# %% One projection per group, then the least-squares fit.
def measure(rf, coords, frame_events, groups, receive, k_shift=False):
    """Every projection of one acquisition: each group of coherently compounded caps heard by each
    receive mask. Returns the projections (..., K), their directions (..., K, 3), their
    flow powers (..., K), the voxels and the axes. The echo frequency is measured once,
    on the first projection, and reused."""
    prf_doppler = PRF_EMISSION / len(frame_events)
    measured, directions, power = [], [], []
    echo_frequency = None
    for group in groups:
        for listening in receive:
            iq, echo_frequency, voxels, axes = doppler_iq(
                rf, coords, frame_events, group, listening, echo_frequency
            )
            velocity, flow_power = kasai(iq, prf_doppler, echo_frequency)
            measured.append(velocity)
            power.append(flow_power)
            directions.append(
                k_shift_direction(iq, echo_frequency)
                if k_shift
                else mean_path_direction(
                    voxels, [frame_events[i] for i in group], listening
                )
            )
    return (
        np.stack(measured, axis=-1),
        np.nan_to_num(np.stack(directions, axis=-2)),
        np.stack(power, axis=-1),
        voxels,
        axes,
    )


def fit(measured, directions, power):
    """Velocity (..., 3) solving measured = directions . v by least squares, each
    projection weighted by its flow power (a stand-in for its SNR). Also returns the
    summed flow power and the weighted RMS misfit (m/s): projections that disagree."""
    weight = power / np.maximum(power.max(axis=-1, keepdims=True), 1e-30)
    root = np.sqrt(weight)
    velocity = (
        np.linalg.pinv(root[..., None] * directions) @ (root * measured)[..., None]
    )
    velocity = velocity[..., 0]
    misfit = measured - (directions @ velocity[..., None])[..., 0]
    residual = np.sqrt(
        np.sum(weight * misfit**2, axis=-1) / np.maximum(weight.sum(axis=-1), 1e-30)
    )
    return velocity, power.sum(axis=-1), residual


# %% Receiver noise.
def receiver_noise_sigma(rf, coords, events):
    """Channel noise std that puts the blood BLOOD_SNR_DB above the noise in the image
    of these events (all caps compounded, all listening). Beamforming is linear, so unit
    noise is processed once and scaled."""
    group = range(len(events))
    blood, echo_frequency, voxels, _ = doppler_iq(rf, coords, events, group)
    unit_noise = np.random.default_rng(0).standard_normal(rf.shape, np.float32)
    noise, *_ = doppler_iq(unit_noise, coords, events, group, None, echo_frequency)
    core = np.linalg.norm(true_velocity(voxels), axis=-1) > 0.5 * PEAK_VELOCITY
    ratio = np.mean(np.abs(blood[:, core]) ** 2) / np.mean(np.abs(noise[:, core]) ** 2)
    return np.sqrt(ratio / 10 ** (BLOOD_SNR_DB / 10))


def add_receiver_noise(rf, level):
    """The same noise draw every time, so designs differ by their processing only."""
    return rf + level * np.random.default_rng(1).standard_normal(rf.shape, np.float32)


# %% Run: full aperture against five groups, on the 4-cap design.
if __name__ == "__main__":
    from helpers import sample, save, score, step4_figure, vessel_cut
    from step2_design_transmits import DESIGNS
    from step3_acquire_rf import acquire

    rf, coords, events = acquire(DESIGNS["4 central caps"])
    rf = add_receiver_noise(rf, receiver_noise_sigma(rf, coords, events))
    every_cap = np.ones(len(positions), bool)

    iq, echo_frequency, voxels, axes = doppler_iq(
        rf, coords, events, range(len(events))
    )
    full_aperture = kasai(iq, PRF_EMISSION / len(events), echo_frequency)
    direction = mean_path_direction(voxels, events, every_cap)
    core = np.linalg.norm(true_velocity(voxels), axis=-1) > 0.5 * PEAK_VELOCITY
    print(f"echo frequency {echo_frequency / 1e6:.2f} MHz")
    print(f"full aperture reads along {unit(direction[core].mean(axis=0)).round(2)}")

    measured, directions, power, voxels, axes = measure(
        rf, coords, events, [range(len(events))], petals()
    )
    estimate = fit(measured, directions, power)
    print(
        {
            k: round(float(v))
            for k, v in score(*estimate, voxels).items()
            if np.ndim(v) == 0
        }
    )

    _, _, plane = vessel_cut(GRID_MM["dz"])
    names = ("all 252 caps", "centre", "petal +x", "petal +y", "petal -x", "petal -y")
    projections = [full_aperture] + [
        (measured[..., k], power[..., k]) for k in range(5)
    ]
    maps = {}
    for name, (projection, flow_power) in zip(names, projections):
        weak = sample(flow_power, axes, plane) < 0.01 * flow_power.max()
        maps[name] = np.where(weak, np.nan, sample(projection, axes, plane))
    source = np.mean([e["virtual_source_mm"] for e in events], axis=0)
    figure = step4_figure(positions, petals(), source, maps, *estimate, axes)
    save(figure, "step4_doppler")
