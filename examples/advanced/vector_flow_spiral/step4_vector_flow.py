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
from scipy.ndimage import map_coordinates, uniform_filter

from step1_spiral_probe import (
    APERTURE_RADIUS_MM,
    CAP_BEAM_HALF_ANGLE_DEG,
    COLORS,
    SPEED_CMAP,
    titled,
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
    along_and_across,
    true_velocity,
)
from step3_acquire_rf import RF_FOLDER
from settings import PACKET, VOXEL_MM

sys.path.insert(0, str(Path(__file__).parents[1] / "flow_doppler"))
from config import SAVE_FIG, fig_folder  # noqa: E402
from doppler_tools import echo_center_frequency, rf2iq, wfilt  # noqa: E402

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


def cone_fnum(half_angle_deg):
    """Receive F-number of a cone: DAS keeps the caps within z/(2F) of the voxel
    laterally, i.e. those that see it within `half_angle_deg` of their axis. The
    aperture then grows with depth, at a constant angle."""
    return 1 / (2 * np.tan(np.deg2rad(half_angle_deg)))


# Every cap listens to every voxel (the step-4 default): a +-68 deg cone.
WIDE_FNUM = 0.2
# The cap beam's -6 dB edge (+-33 deg): only the caps that hear the voxel well.
CAP_CONE_FNUM = cone_fnum(CAP_BEAM_HALF_ANGLE_DEG)

# Receiver noise level of the noisy runs, quoted where a user reads it: the
# clutter-filtered blood echo of the step-4 image stands this far above the noise.
BLOOD_SNR_DB = 20.0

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


# Receive schemes: (kind, receive F-number). Fixed petals sum every cap; the 33 deg
# cone keeps only the caps inside the cap beam's -6 dB edge.
RECEIVE_SCHEMES = {
    "fixed petals": ("petals", WIDE_FNUM),
    "petals, 33 deg cone": ("petals", CAP_CONE_FNUM),
    "around the source": ("source", CAP_CONE_FNUM),
}


def receive_apertures(scheme, transmit_events):
    """Receive sub-apertures of one transmit group: a list of (cap mask, F-number).

    - "petals": the centre and four petals, sitting still on the probe. With every cap
      summed (fixed petals) the viewing angle changes with the voxel, and a far voxel
      may lie outside a whole petal's beam. A narrower cone keeps, per voxel, only the
      caps that hear it well: fewer deaf caps adding noise, but fewer caps adding signal.
    - "source": one disc of caps centred on the firing caps (radius = the cap cone at
      the vessel depth). It looks from where the wave came from, so every angle must
      come from spreading the transmits.
    """
    kind, fnum = RECEIVE_SCHEMES[scheme]
    if kind == "source":
        source = np.mean([e["virtual_source_mm"][:2] for e in transmit_events], axis=0)
        radius = VESSEL_CENTER_MM[2] / (2 * fnum)
        disc = np.hypot(*(positions[:, :2] - source).T) <= radius
        return [(disc, fnum)]
    return [(group, fnum) for group in receive_groups(positions).values()]


def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def heard_direction(points, listening, fnum):
    """Mean direction from the caps that DAS sums for each voxel, toward the voxel.

    The Doppler phase follows the caps actually summed, those of `listening` within
    z/(2 fnum) of the voxel laterally, not the centroid of the whole group. NaN where
    no cap of the group hears the voxel.
    """
    points = np.asarray(points, float)
    total = np.zeros(points.shape)
    for cap in positions[listening]:
        offset = points - cap
        heard = np.hypot(offset[..., 0], offset[..., 1]) <= points[..., 2] / (2 * fnum)
        total += heard[..., None] * unit(offset)
    with np.errstate(invalid="ignore"):
        return unit(total)


def sensitivity(points, transmit_events, listening, fnum=WIDE_FNUM):
    """Direction (a_tx + a_rx)/2 that one transmit group + receive group projects onto.

    A compounded group sums waves from several sources, so its Doppler phase follows
    their average direction; a_rx is the mean direction of the caps that hear the point.
    """
    from_transmit = np.mean(
        [unit(points - event["virtual_source_mm"]) for event in transmit_events], axis=0
    )
    return (from_transmit + heard_direction(points, listening, fnum)) / 2


def doppler_iq(
    rf,
    coords,
    frame_events,
    group,
    listening=None,
    echo_frequency=None,
    fnum=WIDE_FNUM,
    clutter_filter="mean",
    grid_mm=None,
):
    """Clutter-filtered IQ packet of one transmit group heard by one receive group.

    `frame_events` is one frame of emissions, repeated in `rf` frame after frame; the
    events of `group` are compounded coherently into one image per frame. The echo
    frequency is measured on the beamformed frames unless given. `clutter_filter` is a
    key of CLUTTER_FILTERS, or None to keep everything (only for a tissue-free phantom).
    `grid_mm` replaces the default image grid (the phantom box).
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
            rf[emissions],
            frame_coords,
            events,
            probe,
            grid_mm or GRID_MM,
            listening,
            fnum,
        )
        frames.append(volume)
    frames = np.stack(frames)
    if echo_frequency is None:
        echo_frequency = echo_center_frequency(frames, 1 / DEPTH_SAMPLING_HZ)
    voxels = np.stack(np.meshgrid(*axes.values(), indexing="ij"), axis=-1)
    iq = rf2iq(frames, DEPTH_SAMPLING_HZ, echo_frequency)
    if clutter_filter is not None:
        iq = CLUTTER_FILTERS[clutter_filter](iq)
    return iq, echo_frequency, voxels, axes


# Still tissue returns the same echo in every frame of the packet, blood does not.
# "mean": subtract the slow-time mean of each voxel (a fixed high-pass filter).
# "SVD": stack the packet as a (frames x voxels) Casorati matrix and drop its strongest
# singular component, the one shared by the most energetic, most coherent echo: tissue.
# It adapts to moving tissue; with perfectly still tissue it removes about the same
# thing as the mean. One component, because the tissue here does not move.
CLUTTER_FILTERS = {
    "mean": lambda iq: wfilt(iq, "poly", 0),
    "SVD": lambda iq: wfilt(iq, "eig", 0),
}


def kasai_velocity(iq, prf_doppler, echo_frequency):
    """Velocity projection, flow power and coherence: the Kasai autocorrelation estimator.

    The colour-Doppler estimator of Kasai et al. (IEEE Trans. Sonics Ultrason. 1985).
    Between two consecutive frames (1/PRF apart) a scatterer moving at v along the
    projection direction shortens the round trip by 2 v / PRF, so its echo phase turns
    by 4 pi f v / (c PRF). R(1) = sum of conj(frame n) x frame n+1 over the packet averages
    that turn, weighting each frame pair by its echo strength; its angle gives v.
    Past the Nyquist velocity c PRF / (4 f) the phase passes pi and wraps (aliasing).
    Coherence |R(1)| / R(0) (R(0) = mean echo power) is 1 for a clean, steady phase turn
    and near 0 for noise, whose phase jumps at random from frame to frame.
    """
    r1 = np.mean(np.conj(iq[:-1]) * iq[1:], axis=0)
    r0 = (np.abs(iq) ** 2).mean(axis=0)
    velocity = -C * prf_doppler / (4 * np.pi * echo_frequency) * np.angle(r1)
    return velocity, r0, np.abs(r1) / np.maximum(r0, 1e-30)


def velocity_window(prf_doppler, echo_frequency, clutter_filter="mean"):
    """The projected speeds one acquisition can measure: (lowest, highest) in m/s.

    Highest: the Nyquist velocity c PRF / (4 f). Lowest: the clutter-filter cutoff,
    where the mean-subtraction filter passes half the power. Over a packet of N frames
    it removes Doppler shifts slower than about PRF / (2N), so a slower projection is
    attenuated with the tissue. Found numerically by filtering pure slow-time tones;
    an SVD filter adapts to the data, but with still tissue it cuts at about the same
    place.
    """
    v_nyquist = C * prf_doppler / (4 * echo_frequency)
    if clutter_filter is None:
        return 0.0, v_nyquist
    shifts = np.linspace(0, 0.5, 2001)  # Doppler shift / PRF
    tones = np.exp(2j * np.pi * np.outer(np.arange(PACKET), shifts))
    passed = np.mean(np.abs(CLUTTER_FILTERS["mean"](tones)) ** 2, axis=0)
    cutoff = shifts[np.argmax(passed >= 0.5)]
    return C * cutoff * prf_doppler / (2 * echo_frequency), v_nyquist


ESTIMATORS = ("least squares", "power-weighted")


def image_direction(iq, echo_frequency, smooth=(3, 3, 9)):
    """Projection direction read from the image itself, not from the probe geometry.

    The Doppler phase a voxel turns between frames is k . (displacement), with k the
    local spatial frequency of the image (rad/m): the echo phase advances by k . dr
    when a scatterer moves dr. Geometry predicts k = 4 pi f (a_tx + a_rx) / (2 c), but
    the caps' directivity, the pulse spectrum and the beamformer's low-pass reshape it.
    Here k is measured as the phase step between neighbouring voxels, the spatial
    counterpart of the Kasai R(1) (Loupas et al., IEEE TUFFC 1995, estimate the axial
    part this way), averaged over the packet and a few voxels. The depth part adds
    back the carrier the IQ demodulation removed. Returned as the direction the
    Kasai projection reads along: d = k c / (4 pi f), (..., 3).
    """
    step_m = 1e-3 * np.array([GRID_MM[k] for k in ("dx", "dy", "dz")])
    k = []
    for axis in range(3):
        ahead = [slice(None)] * 4
        behind = [slice(None)] * 4
        ahead[axis + 1], behind[axis + 1] = slice(1, None), slice(None, -1)
        product = np.sum(iq[tuple(ahead)] * np.conj(iq[tuple(behind)]), axis=0)
        product = np.pad(product, [(0, int(a == axis)) for a in range(3)], mode="edge")
        product = uniform_filter(product.real, smooth) + 1j * uniform_filter(
            product.imag, smooth
        )
        k.append(np.angle(product) / step_m[axis])
    k[2] = k[2] + 4 * np.pi * echo_frequency / C
    return np.stack(k, axis=-1) * C / (4 * np.pi * echo_frequency)


def measure_projections(
    rf,
    coords,
    frame_events,
    transmit_groups,
    scheme,
    frame_slots=None,
    clutter_filter="mean",
    directions="model",
):
    """Every Doppler projection of one acquisition, before any fit.

    Each (transmit group, receive aperture) pair gives one projection of the velocity
    along (a_tx + a_rx)/2. `frame_slots` is the number of emission periods per frame
    (default: one per fired cap; more when the frame holds idle slots), which sets the
    Doppler PRF. Returns the projections (..., K), their directions (..., K, 3; zero
    where no cap hears the voxel), their flow powers (..., K), the voxel positions, the
    grid axes and the Kasai coherence of each projection (..., K). `directions`:
    "model" from the probe geometry, (a_tx + a_rx)/2; "image" measured from each
    projection's image (see `image_direction`).
    `scheme` is a key of RECEIVE_SCHEMES, or the receive apertures themselves as a
    list of (cap mask, F-number).
    """
    prf_doppler = PRF_EMISSION / (frame_slots or len(frame_events))
    projections, sensitivities, power, coherence = [], [], [], []
    echo_frequency = None
    for group in transmit_groups:
        events = [frame_events[i] for i in group]
        apertures = (
            receive_apertures(scheme, events) if isinstance(scheme, str) else scheme
        )
        for listening, fnum in apertures:
            iq, echo_frequency, voxels, axes = doppler_iq(
                rf,
                coords,
                frame_events,
                group,
                listening,
                echo_frequency,
                fnum,
                clutter_filter,
            )
            projection, flow_power, coherent = kasai_velocity(
                iq, prf_doppler, echo_frequency
            )
            projections.append(projection)
            coherence.append(coherent)
            sensitivities.append(
                image_direction(iq, echo_frequency)
                if directions == "image"
                else sensitivity(voxels, events, listening, fnum)
            )
            power.append(flow_power)
    return (
        np.stack(projections, axis=-1),
        np.nan_to_num(np.stack(sensitivities, axis=-2)),
        np.stack(power, axis=-1),
        voxels,
        axes,
        np.stack(coherence, axis=-1),
    )


def fit_vectors(measured, directions, power, estimator="power-weighted"):
    """Per-voxel 3-D velocity from K projections, and how far to trust it.

    Solves measured = A v for v by (weighted) least squares, A stacking the directions.
    "least squares" counts every projection that hears the voxel equally;
    "power-weighted" weights each by its flow power, a proxy for its SNR, so a
    projection made of faint echoes (far caps, off-beam voxels) pulls less.
    Returns the velocity (..., 3) in m/s, the summed flow power, and the weighted RMS
    residual (m/s): projections that disagree flag a voxel not to trust.
    """
    # ponytail: flow power also counts noise power, so at low SNR the weights flatten;
    # a noise-floor-subtracted power would be the next refinement.
    heard = power > 0
    if estimator == "power-weighted":
        weight = power / np.maximum(power.max(axis=-1, keepdims=True), 1e-30)
    else:
        weight = heard.astype(float)
    root = np.sqrt(weight)
    velocity = (
        np.linalg.pinv(root[..., None] * directions) @ (root * measured)[..., None]
    )[..., 0]
    misfit = measured - (directions @ velocity[..., None])[..., 0]
    residual = np.sqrt(
        np.sum(weight * misfit**2, axis=-1) / np.maximum(weight.sum(axis=-1), 1e-30)
    )
    return velocity, power.sum(axis=-1), residual


def estimate_vectors(
    rf,
    coords,
    frame_events,
    transmit_groups,
    scheme="fixed petals",
    estimator="power-weighted",
):
    """Per-voxel 3-D velocity, summed flow power, fit residual, voxels and axes."""
    measured, directions, power, voxels, axes, _ = measure_projections(
        rf, coords, frame_events, transmit_groups, scheme
    )
    return (*fit_vectors(measured, directions, power, estimator), voxels, axes)


def receiver_noise_sigma(rf, coords, events):
    """Channel noise that puts the blood BLOOD_SNR_DB above the noise in the step-4 image.

    Noise belongs to the amplifier, so one level serves every design. Beamforming and
    IQ demodulation are linear, so unit noise is processed once and scaled:
    sigma = sqrt(P_blood / P_unit_noise / 10^(SNR/10)) over the vessel core.
    """
    group = range(len(events))
    blood_iq, echo_frequency, voxels, _ = doppler_iq(rf, coords, events, group)
    unit_noise = np.random.default_rng(0).standard_normal(rf.shape, np.float32)
    noise_iq, *_ = doppler_iq(unit_noise, coords, events, group, None, echo_frequency)
    core = vessel_core(voxels)
    blood_power, noise_power = (
        np.mean(np.abs(iq[:, core]) ** 2) for iq in (blood_iq, noise_iq)
    )
    return np.sqrt(blood_power / noise_power / 10 ** (BLOOD_SNR_DB / 10))


def add_receiver_noise(rf, level):
    """White noise of std `level` on every channel and sample; the same draw every time,
    so two designs differ by their processing, not by their noise luck."""
    return rf + level * np.random.default_rng(1).standard_normal(rf.shape, np.float32)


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


def kept_blocks(points, velocity, weight, block, keep=0.05):
    """Every block's centre and pooled vector, and whether it is shown: its trust is at
    least `keep` of the best block and its speed below the aliasing limit (a faster
    reading has wrapped)."""
    pooled, total = pool(velocity, weight, block)
    centres, _ = pool(points, np.ones(weight.shape), block)
    kept = (total >= keep * total.max()) & (
        np.linalg.norm(pooled, axis=-1) < NYQUIST_VELOCITY
    )
    return centres, pooled, kept


def trusted_arrows(points, velocity, weight, block, keep=0.05):
    """The shown arrows: centres and pooled vectors of the kept blocks."""
    centres, pooled, kept = kept_blocks(points, velocity, weight, block, keep)
    return centres[kept], pooled[kept]


SEGMENTS = ("shallow", "middle", "deep")


def tube_segment(points):
    """0, 1, 2 for the shallow, middle and deep third of the tube (the axis dips into
    depth, so moving along it moves deeper)."""
    along, _ = along_and_across(points)
    return np.digitize(along, [-VESSEL_LENGTH_MM / 6, VESSEL_LENGTH_MM / 6])


def score(velocity, flow_power, residual, voxels):
    """How well one estimate measures the flow, and where.

    Accuracy, per third of the tube so a position dependence shows, over the vessel
    core, in % of the peak velocity: lateral SD (mean of vx, vy), axial SD (vz), the
    size of the mean error vector (bias), and the mean angle to the true vector.
    Detection, over the whole volume, on the arrows the figures show: precision = share
    of shown arrows inside the vessel (the rest are false flow), recall = share of the
    vessel's blocks that show an arrow (the rest is missed flow).
    """
    core, segment = vessel_core(voxels), tube_segment(voxels)
    truth = true_velocity(voxels)
    result = {}
    for k, name in enumerate(SEGMENTS):
        part = core & (segment == k)
        error = 100 * (velocity[part] - truth[part]) / PEAK_VELOCITY
        cosine = np.sum(unit(velocity[part]) * unit(truth[part]), axis=-1)
        result[name] = {
            "lateral SD": error[:, :2].std(axis=0).mean(),
            "axial SD": error[:, 2].std(),
            "bias": np.linalg.norm(error.mean(axis=0)),
            "direction error (deg)": np.degrees(
                np.arccos(np.clip(cosine, -1, 1))
            ).mean(),
        }
    block = tuple(int(round(POOL_MM / GRID_MM[k])) for k in ("dx", "dy", "dz"))
    centres, _, kept = kept_blocks(voxels, velocity, trust(flow_power, residual), block)
    inside = np.linalg.norm(true_velocity(centres), axis=-1) > 0
    result["precision (%)"] = 100 * inside[kept].mean()
    result["recall (%)"] = 100 * kept[inside].mean()
    return result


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

    fig = plt.figure(figsize=(13, 10), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.1])
    along = top.subplots()
    along.grid(False)
    along.imshow(
        np.nan_to_num(sample(power_db, axes, plane), nan=-60).T,
        extent=[s[0], s[-1], t[-1], t[0]],
        cmap="gray",
        vmin=-30,
        vmax=0,
        aspect="equal",
    )
    for edge in (-VESSEL_RADIUS_MM, VESSEL_RADIUS_MM):
        along.axhline(edge, color=COLORS["yellow"], ls=(0, (4, 3)), lw=1.2)
    along.text(s[0] + 1, -VESSEL_RADIUS_MM - 0.4, "vessel wall", color=COLORS["yellow"])
    in_plane = np.stack(
        [(centres - VESSEL_CENTER_MM) @ u, (centres - VESSEL_CENTER_MM) @ w]
    )
    quiver_style = {
        "angles": "xy",
        "scale_units": "xy",
        "scale": PEAK_VELOCITY / POOL_MM,
    }
    along.quiver(
        *in_plane,
        truth @ u,
        truth @ w,
        color="white",
        width=0.0016,
        label="true flow",
        **quiver_style,
    )
    measured_arrows = along.quiver(
        *in_plane,
        arrows @ u,
        arrows @ w,
        np.linalg.norm(arrows, axis=-1),
        cmap=SPEED_CMAP,
        clim=(0, PEAK_VELOCITY),
        width=0.0032,
        label="measured flow",
        **quiver_style,
    )
    top.colorbar(
        measured_arrows,
        cax=along.inset_axes([1.015, 0.0, 0.018, 1.0]),
        label="measured speed (m/s)",
    )
    along.set(
        xlabel="position along the vessel (mm)",
        ylabel="depth across the vessel (mm)",
    )
    titled(
        along,
        "A   Along the vessel: measured (coloured by speed) and true (white) velocity",
        "Grey: power Doppler, the blood echo left after the clutter filter. One arrow = "
        f"mean velocity over a {POOL_MM:.0f} x {POOL_MM:.0f} mm block,\n"
        "drawn only where the block's trust passes the gate; length proportional to speed.",
    )
    along.legend(
        handles=[
            plt.Line2D([], [], color="white", marker=">", lw=1.5, label="true flow"),
            plt.Line2D(
                [],
                [],
                color=SPEED_CMAP(0.75),
                marker=">",
                lw=2.5,
                label="measured flow",
            ),
        ],
        loc="lower right",
        ncols=2,
        frameon=True,
        facecolor="#3a3a38",
        labelcolor="white",
        edgecolor="none",
    )

    end_on, profile = bottom.subplots(1, 2, width_ratios=[1, 1.35])
    end_on.grid(False)
    image = end_on.imshow(
        lumen.T,
        extent=[a[0], a[-1], a[-1], a[0]],
        cmap=SPEED_CMAP,
        vmin=0,
        vmax=PEAK_VELOCITY,
    )
    end_on.add_patch(
        plt.Circle((0, 0), VESSEL_RADIUS_MM, fill=False, color=COLORS["orange"], lw=1.5)
    )
    end_on.set(xlabel="horizontal (mm)", ylabel="depth (mm)")
    titled(
        end_on,
        "B   Cross-section: measured speed",
        "Circle: vessel wall. Averaged over the\ncentral 30 mm of tube, weighted by trust.",
    )
    bottom.colorbar(image, ax=end_on, label="m/s", shrink=0.8)

    measured_peak = max(lumen[centre, centre], 1e-9)
    profile.axvspan(-VESSEL_RADIUS_MM, VESSEL_RADIUS_MM, color=COLORS["grid"], lw=0)
    profile.text(
        0, 1.33 * PEAK_VELOCITY, "inside the vessel", ha="center", color=COLORS["muted"]
    )
    profile.plot(a, poiseuille, color=COLORS["ink"], lw=2.5, label="true (parabolic)")
    profile.plot(
        a, lumen[:, centre], color=COLORS["blue"], label="measured, horizontal"
    )
    profile.plot(
        a, lumen[centre, :], color=COLORS["orange"], label="measured, in depth"
    )
    profile.annotate(
        f"measured peak = {100 * measured_peak / PEAK_VELOCITY:.0f} % of the true peak",
        xy=(0, measured_peak),
        xytext=(-6.8, 1.12 * PEAK_VELOCITY),
        arrowprops={"arrowstyle": "-", "color": COLORS["muted"], "lw": 0.8},
        color=COLORS["muted"],
    )
    titled(
        profile,
        "C   Velocity profile across the vessel",
        "Speed along the vessel through its axis, same average as B. A flatter,\n"
        "lower curve than the true one is a systematic error (bias).",
    )
    profile.set(
        xlabel="distance from the vessel axis (mm)",
        ylabel="speed along the vessel (m/s)",
        ylim=(-0.1 * PEAK_VELOCITY, 1.4 * PEAK_VELOCITY),
    )
    profile.legend(loc="upper right")
    fig.suptitle(design, x=0.01, ha="left", fontsize=14, fontweight="bold")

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
            cmap=SPEED_CMAP,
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
