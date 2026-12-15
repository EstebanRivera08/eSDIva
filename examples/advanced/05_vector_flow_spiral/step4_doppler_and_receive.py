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
geometry, or from the k shift measured in the image itself: the Doppler phase turns by
k . dr when the blood moves dr, k being the image's local spatial frequency. k is
measured as the phase step between neighbouring voxels, the spatial twin of Kasai's
R(1) (Loupas et al., IEEE TUFFC 1995, along depth; here along all three axes). Step 5
compares the two.

Receiver noise: white noise on every channel, set so that the blood stands 20 dB above
it in the 4-central-caps image. One level for every design: noise belongs to the
amplifier, not to the sequence.

    uv run examples/advanced/05_vector_flow_spiral/step4_doppler_and_receive.py
"""

# %% Setup.

import numpy as np
from scipy.ndimage import uniform_filter

from settings import PACKET
from step1_probe_and_phantom import (
    APERTURE_RADIUS_MM,
    PEAK_VELOCITY,
    PRF_EMISSION,
    C,
    FC,
    beamform,
    probe_at_virtual_sources,
    spiral_positions,
    true_velocity,
    unit,
)
from step3_acquire_rf import GRID_MM, frame_coords

from esdiva.beamforming import (
    RF2IQ,
    echo_center_frequency,
    kasai_velocity,
    svd_clutter_filter,
)


DEPTH_SAMPLING_HZ = C / (2 * GRID_MM["dz"] * 1e-3)  # a depth sample is a round trip
BLOOD_SNR_DB = 20.0
positions = spiral_positions()
probe = probe_at_virtual_sources(positions)
radius = np.hypot(positions[:, 0], positions[:, 1])
azimuth = np.degrees(np.arctan2(positions[:, 1], positions[:, 0]))


# %% Receive groups: the centre and the petals.
def petals(sectors=4, width_deg=90):
    """Receive masks: the centre disc, then `sectors` outer sectors `width_deg` wide,
    every 360 / sectors degrees (they overlap when wider than that)."""
    outer = radius > APERTURE_RADIUS_MM / 2
    masks = [~outer]
    for centre in np.arange(sectors) * 360 / sectors:
        offset = (azimuth - centre + 180) % 360 - 180
        masks.append(outer & (np.abs(offset) < width_deg / 2))
    return masks


# %% Doppler: beamform each frame, demodulate, remove the tissue, Kasai.
def beamform_frames(rf, coords, events, tx_group, listening=None, grid_mm=GRID_MM):
    """One volume per frame (frames, x, y, z): the caps of `tx_group` coherently
    compounded, heard by the `listening` caps; also the grid axes."""
    n = len(events)
    frames = []
    for frame in range(len(rf) // n):
        emissions = [frame * n + i for i in tx_group]
        volume, axes = beamform(
            rf[emissions],
            frame_coords(coords, emissions),
            [events[i] for i in tx_group],
            probe,
            grid_mm,
            listening,
        )
        frames.append(volume)
    return np.stack(frames), axes


def to_iq(frames, echo_frequency=None):
    """Baseband IQ of the frames along depth (Learn 06, 09), and the echo frequency.

    The echo frequency is measured on the beamformed IQ unless given (Learn 11): the
    echo is centred well below the 1 MHz drive, and velocity scales as 1 / f. The
    frames are then demodulated at that frequency, so the echo band sits at 0 Hz."""
    t0 = 2 * GRID_MM["z_extent"][0] * 1e-3 / C
    if echo_frequency is None:
        first = RF2IQ(frames, DEPTH_SAMPLING_HZ, FC, t0=t0, numtaps=31)
        echo_frequency = echo_center_frequency(first, DEPTH_SAMPLING_HZ, fc=FC)
    iq = RF2IQ(frames, DEPTH_SAMPLING_HZ, echo_frequency, t0=t0, numtaps=31)
    return iq, echo_frequency


def remove_clutter(iq):
    """SVD clutter filter on each Doppler packet of PACKET frames (Demené et al., IEEE
    TMI 2015): the strongest component, the still tissue, is removed from the frames."""
    blocks = iq.reshape(-1, PACKET, *iq.shape[1:])
    return np.stack([svd_clutter_filter(b, n_tissue=1) for b in blocks]).reshape(
        iq.shape
    )


def voxel_positions(axes):
    """(x, y, z) of every voxel, in mm: shape (Nx, Ny, Nz, 3)."""
    return np.stack(np.meshgrid(*axes.values(), indexing="ij"), axis=-1)


def kasai(iq, prf_doppler, echo_frequency):
    """Projected velocity (m/s, Learn 11) and the blood echo power, mean |IQ|²."""
    velocity = kasai_velocity(iq, prf_doppler, echo_frequency, c=C)
    return velocity, np.mean(np.abs(iq) ** 2, axis=0)


# %% Projection directions: mean path (geometry) or k shift (image).
def mean_path_direction(points, events, listening):
    """(a_tx + a_rx) / 2 from the geometry: a_tx averaged over the compounded sources,
    a_rx over the listening caps that hear each point."""
    a_tx = np.mean([unit(points - e["virtual_source_mm"]) for e in events], axis=0)
    total = np.zeros(points.shape)
    for cap in positions[listening]:
        offset = points - cap
        heard = (
            np.hypot(offset[..., 0], offset[..., 1]) <= points[..., 2] / 0.4
        )  # F/0.2
        total += heard[..., None] * unit(offset)
    with np.errstate(invalid="ignore"):
        return (a_tx + unit(total)) / 2


def _neighbour_product(iq, axis, smooth):
    """Sum over frames of each voxel x conj(its neighbour behind along `axis`), smoothed.
    Its angle is the phase step between neighbouring voxels."""
    n = iq.shape[axis + 1]
    ahead = np.take(iq, range(1, n), axis=axis + 1)
    behind = np.take(iq, range(n - 1), axis=axis + 1)
    product = np.sum(ahead * np.conj(behind), axis=0)
    product = np.pad(product, [(0, int(a == axis)) for a in range(3)], mode="edge")
    return uniform_filter(product.real, smooth) + 1j * uniform_filter(
        product.imag, smooth
    )


def k_shift_direction(iq, echo_frequency, smooth=(3, 3, 9)):
    """The direction a projection reads along, measured in its own image:
    k = phase step / voxel size per axis, then d = k c / (4 pi f)."""
    step_m = 1e-3 * np.array([GRID_MM[k] for k in ("dx", "dy", "dz")])
    k = [
        np.angle(_neighbour_product(iq, axis, smooth)) / step_m[axis]
        for axis in range(3)
    ]
    k[2] = k[2] + 4 * np.pi * echo_frequency / C  # the carrier IQ demodulation removed
    return np.stack(k, axis=-1) * C / (4 * np.pi * echo_frequency)


# %% One projection per (TX group, RX group), then the least-squares fit.
def projections(rf, coords, events, tx_groups, rx_groups, k_shift=False):
    """Every projection of one acquisition, one per TX group x RX mask: velocities
    (..., K), directions (..., K, 3), flow powers (..., K), voxels and axes."""
    prf_doppler = PRF_EMISSION / len(events)
    measured, directions, power = [], [], []
    echo_frequency = None  # measured on the first projection, then reused
    for tx_group in tx_groups:
        for listening in rx_groups:
            frames, axes = beamform_frames(rf, coords, events, tx_group, listening)
            iq, echo_frequency = to_iq(frames, echo_frequency)
            iq = remove_clutter(iq)
            velocity, flow_power = kasai(iq, prf_doppler, echo_frequency)
            measured.append(velocity)
            power.append(flow_power)
            if k_shift:
                directions.append(k_shift_direction(iq, echo_frequency))
            else:
                fired = [events[i] for i in tx_group]
                directions.append(
                    mean_path_direction(voxel_positions(axes), fired, listening)
                )
    return (
        np.stack(measured, axis=-1),
        np.nan_to_num(np.stack(directions, axis=-2)),
        np.stack(power, axis=-1),
        voxel_positions(axes),
        axes,
    )


def fit_velocity(measured, directions, power):
    """Velocity (..., 3) solving measured = directions . v by weighted least squares
    (weight = flow power, a stand-in for SNR); also summed power and RMS misfit (m/s)."""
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
    """Channel noise std putting the blood BLOOD_SNR_DB above noise in the image of these
    events. Beamforming is linear, so unit noise is processed once and scaled."""
    group = range(len(events))
    frames, axes = beamform_frames(rf, coords, events, group)
    iq, echo_frequency = to_iq(frames)
    blood = remove_clutter(iq)
    unit_noise = np.random.default_rng(0).standard_normal(rf.shape, np.float32)
    noise_frames, _ = beamform_frames(unit_noise, coords, events, group)
    noise = remove_clutter(to_iq(noise_frames, echo_frequency)[0])
    core = (
        np.linalg.norm(true_velocity(voxel_positions(axes)), axis=-1)
        > 0.5 * PEAK_VELOCITY
    )
    ratio = np.mean(np.abs(blood[:, core]) ** 2) / np.mean(np.abs(noise[:, core]) ** 2)
    return np.sqrt(ratio / 10 ** (BLOOD_SNR_DB / 10))


def add_receiver_noise(rf, level):
    """The same noise draw every time, so designs differ by their processing only."""
    return rf + level * np.random.default_rng(1).standard_normal(rf.shape, np.float32)


# %% Run: full aperture against five groups, on the 4-cap design.
def projection_maps(full_aperture, measured, power, axes):
    """Each projected speed on the vessel cut, blanked where the flow power is weak."""
    from scoring import sample, vessel_cut

    _, _, plane = vessel_cut(GRID_MM["dz"])
    names = ("all 252 caps", "centre", "petal +x", "petal +y", "petal -x", "petal -y")
    pairs = [full_aperture] + [(measured[..., k], power[..., k]) for k in range(5)]
    maps = {}
    for name, (projection, flow_power) in zip(names, pairs):
        weak = sample(flow_power, axes, plane) < 0.01 * flow_power.max()
        maps[name] = np.where(weak, np.nan, sample(projection, axes, plane))
    return maps


if __name__ == "__main__":
    from figures import save, step4_figure
    from scoring import score
    from step2_design_transmits import DESIGNS
    from step3_acquire_rf import acquire

    rf, coords, events = acquire(DESIGNS["4 central caps"])
    rf = add_receiver_noise(rf, receiver_noise_sigma(rf, coords, events))
    every_cap = np.ones(len(positions), bool)
    all_caps = range(len(events))

    # Question 1: the full aperture measures about one component.
    frames, axes = beamform_frames(rf, coords, events, all_caps)
    iq, echo_frequency = to_iq(frames)
    full_aperture = kasai(
        remove_clutter(iq), PRF_EMISSION / len(events), echo_frequency
    )
    voxels = voxel_positions(axes)
    direction = mean_path_direction(voxels, events, every_cap)
    core = np.linalg.norm(true_velocity(voxels), axis=-1) > 0.5 * PEAK_VELOCITY
    print(f"echo frequency {echo_frequency / 1e6:.2f} MHz")
    print(f"full aperture reads along {unit(direction[core].mean(axis=0)).round(2)}")

    # Question 2: five receive groups, fitted into one vector.
    measured, directions, power, voxels, axes = projections(
        rf, coords, events, [all_caps], petals()
    )
    estimate = fit_velocity(measured, directions, power)
    numbers = score(*estimate, voxels)
    print({k: round(float(v)) for k, v in numbers.items() if np.ndim(v) == 0})

    maps = projection_maps(full_aperture, measured, power, axes)
    source = np.mean([e["virtual_source_mm"] for e in events], axis=0)
    figure = step4_figure(positions, petals(), source, maps, *estimate, axes)
    save(figure, "step4_doppler")
