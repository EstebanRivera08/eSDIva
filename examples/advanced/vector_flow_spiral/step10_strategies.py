"""
Step 10: other ways to measure the vector with this probe, and which arrows to trust.

Same RF as step 9 (8 caps on two rings, Hadamard), processing only. The strategies:

- Doppler, 40 projections (the step-8 best): each cap's image heard by five petals,
  Kasai per projection, power-weighted least squares. Petals split the aperture, so
  each projection sees a coarse resolution cell.
- Doppler, 8 caps summed, 5 projections: the 8 cap images summed coherently before the
  petals. A spread transmit aperture lowers the two-way floor; fewer projections.
- Either Doppler variant with image directions: each projection's direction measured
  as the local spatial frequency of its own image (step 9, H4) instead of taken from
  the probe geometry.
- Caps summed in pairs (20 projections) or fours (10): between 40 separate
  projections (low random error, high floor) and all 8 summed (low floor, 5).
- Speckle tracking + Kasai: the full aperture, 8 caps summed, one image per frame with
  the finest cell the probe has. The lateral motion is found by matching the speckle
  pattern between frames (block matching: the shift that maximizes the normalized
  cross-correlation, refined to a fraction of a voxel by a parabola through the peak);
  the motion along the beam comes from the Kasai phase, more precise than a match on a
  1 MHz envelope. No aperture split, so no angle diversity needed.

And four ways to decide which arrows to show (on the 40-projection Doppler), each
swept from lenient to strict to trace precision against recall:

- flow power: the blood echo left after the clutter filter;
- Kasai coherence |R(1)| / R(0): a steady phase turn, not noise;
- projection agreement: the fit residual relative to the speed;
- split-aperture agreement: two fits from interleaved halves of the caps (even, odd).
  A ghost lands in a different place for each half; real flow does not move.

Run step 9 first: it simulates the RF and sets the noise level.

    uv run examples/advanced/vector_flow_spiral/step10_strategies.py
"""

import pickle

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter

from step1_spiral_probe import COLORS, FIG_FOLDER, SAVE_FIG, decode, titled
from step2_flow_phantom import PEAK_VELOCITY, PRF_EMISSION, true_velocity
from step4_vector_flow import (
    BLOOD_SNR_DB,
    GRID_MM,
    POOL_MM,
    SEGMENTS,
    WIDE_FNUM,
    add_receiver_noise,
    doppler_iq,
    fit_vectors,
    flow_figures,
    kasai_velocity,
    measure_projections,
    pool,
    save_flow_figures,
    score,
    sensitivity,
    trust,
)
from step9_hypothesis_tests import (
    ONE_BY_ONE,
    RESULTS_FILE as STEP9_RESULTS,
    acquire,
    centre_ratio,
    events,
)
from settings import OUT, SETTINGS, VOXEL_MM

NOISY = f"blood {BLOOD_SNR_DB:.0f} dB above receiver noise"
REGIMES = ("no noise", NOISY)
RESULTS_FILE = OUT / "strategies.pkl"
PRF_DOPPLER = PRF_EMISSION / len(events)
LAG = 2  # frames between the patterns matched: 0.7 mm at 0.45 m/s (4 decorrelates)
KERNEL_MM = (2.0, 2.0, 2.0)  # block matched (x, y, depth)
SEARCH_MM = (2.0, 2.0, 1.5)  # largest shift tried (x, y, depth)
# Each inner-ring cap (0-3) with its neighbour on the outer ring (4-7): the pair keeps
# its side of the probe, so the transmit tilt and the angle spread survive the sum.
PAIRS = [[0, 4], [1, 5], [2, 6], [3, 7]]
FOURS = [[0, 4, 1, 5], [2, 6, 3, 7]]
FINE_GRID_MM = {**GRID_MM, "dx": VOXEL_MM / 2, "dy": VOXEL_MM / 2}
STRATEGIES = (
    "Doppler, 40 projections",
    "Doppler, 40 projections, image directions",
    "Doppler, 8 caps summed, 5 projections",
    "Doppler, 8 caps summed, image directions",
    "Doppler, caps summed in pairs, image directions",
    "Doppler, caps summed in fours, image directions",
    "Speckle tracking + Kasai, full aperture",
)


def block_sum(volume, block):
    """Sum over blocks of `block` voxels per axis (the last partial block is dropped)."""
    shape = [n // b * b for n, b in zip(volume.shape, block)]
    split = [d for n, b in zip(shape, block) for d in (n // b, b)]
    return volume[tuple(slice(0, n) for n in shape)].reshape(split).sum(axis=(1, 3, 5))


def track_speckle(envelope, block, search):
    """Speckle shift between frames LAG apart, per block: (Bx, By, Bz, 3) voxels and peak NCC.

    Normalized cross-correlation of the envelope (local mean removed), summed over every
    frame pair of the packet, for each integer shift up to `search` voxels; a parabola
    through the peak and its two neighbours gives the fractional shift on each axis.
    """
    detail = envelope - uniform_filter(envelope, size=(1, *block))
    first, second = detail[:-LAG], detail[LAG:]
    energy_first = block_sum((first**2).sum(0), block)
    shifts = [np.arange(-s, s + 1) for s in search]
    ncc = np.zeros((*(len(s) for s in shifts), *energy_first.shape), np.float32)
    for i, sx in enumerate(shifts[0]):
        for j, sy in enumerate(shifts[1]):
            for k, sz in enumerate(shifts[2]):
                moved = np.roll(second, (-sx, -sy, -sz), axis=(1, 2, 3))
                product = block_sum((first * moved).sum(0), block)
                energy = block_sum((moved**2).sum(0), block)
                ncc[i, j, k] = product / np.sqrt(energy_first * energy + 1e-30)
    flat = ncc.reshape(-1, *energy_first.shape)
    best = np.unravel_index(flat.argmax(0), ncc.shape[:3])
    peak = flat.max(0)
    shift = np.zeros((*energy_first.shape, 3))
    index = np.indices(energy_first.shape)
    for axis in range(3):
        centre = best[axis]
        inner = (centre > 0) & (centre < ncc.shape[axis] - 1)
        neighbour = []
        for step in (-1, 1):
            at = list(best)
            at[axis] = np.clip(centre + step, 0, ncc.shape[axis] - 1)
            neighbour.append(ncc[(*at, *index)])
        curvature = neighbour[0] - 2 * peak + neighbour[1]
        fraction = np.where(
            inner & (curvature < 0),
            0.5
            * (neighbour[0] - neighbour[1])
            / np.where(curvature < 0, curvature, -1),
            0.0,
        )
        shift[..., axis] = shifts[axis][centre] + fraction
    return shift, peak


def speckle_tracking(received, coords):
    """Lateral velocity from speckle tracking, depth velocity from Kasai; standard grid.

    Returns velocity, flow power and a residual-like spread (m/s) from the NCC peak
    (1 - NCC: a poor match is a velocity not to trust), on the step-4 voxel grid.
    """
    iq, echo_frequency, voxels, _ = doppler_iq(
        received, coords, events, range(len(events)), grid_mm=FINE_GRID_MM
    )
    projection, power, _ = kasai_velocity(iq, PRF_DOPPLER, echo_frequency)
    direction = sensitivity(voxels, events, np.ones(252, bool), WIDE_FNUM)
    step = np.array([FINE_GRID_MM[k] for k in ("dx", "dy", "dz")])
    block = tuple(int(round(k / s)) for k, s in zip(KERNEL_MM, step))
    search = tuple(int(round(k / s)) for k, s in zip(SEARCH_MM, step))
    shift, peak = track_speckle(np.abs(iq), block, search)
    velocity_blocks = shift * step * 1e-3 * PRF_DOPPLER / LAG

    def to_voxels(values):  # each block's value on its voxels, NaN past the last block
        full = np.full((*voxels.shape[:3], *values.shape[3:]), np.nan)
        up = values
        for axis, b in enumerate(block):
            up = np.repeat(up, b, axis=axis)
        full[: up.shape[0], : up.shape[1], : up.shape[2]] = up
        return full

    velocity = to_voxels(velocity_blocks)
    # Depth component from the Kasai projection, the lateral part removed from it.
    lateral = np.sum(velocity[..., :2] * direction[..., :2], axis=-1)
    velocity[..., 2] = (projection - lateral) / direction[..., 2]
    spread = PEAK_VELOCITY * (1 - to_voxels(peak))
    standard = (slice(None, None, 2), slice(None, None, 2))
    return (
        np.nan_to_num(velocity[standard]),
        power[standard],
        np.nan_to_num(spread[standard], nan=PEAK_VELOCITY),
    )


def gate_curves(measured, directions, power, coherence, voxels):
    """Precision and recall of the shown 2 mm blocks for each gate, swept over thresholds."""
    velocity, flow_power, residual = fit_vectors(measured, directions, power)
    speed = np.linalg.norm(velocity, axis=-1) + 0.05 * PEAK_VELOCITY
    cap = np.arange(measured.shape[-1]) // 5  # 5 petals per cap
    halves = [
        fit_vectors(measured[..., m], directions[..., m, :], power[..., m])[0]
        for m in (cap % 2 == 0, cap % 2 == 1)
    ]
    gates = {
        "trust (step-4 default)": trust(flow_power, residual),
        "flow power": flow_power,
        "Kasai coherence": np.sum(coherence * power, -1) / np.sum(power, -1),
        "projection agreement": -residual / speed,
        "split-aperture agreement": -np.linalg.norm(halves[0] - halves[1], axis=-1)
        / speed,
    }
    block = tuple(int(round(POOL_MM / GRID_MM[k])) for k in ("dx", "dy", "dz"))
    centres, _ = pool(voxels, np.ones(voxels.shape[:3]), block)
    inside = np.linalg.norm(true_velocity(centres), axis=-1) > 0
    curves = {}
    for name, gate in gates.items():
        value, _ = pool(np.nan_to_num(gate)[..., None], np.ones(gate.shape), block)
        value = value[..., 0]
        thresholds = np.quantile(value, np.linspace(0, 0.995, 200))
        curves[name] = np.array(
            [
                [100 * inside[value >= t].mean(), 100 * (value >= t)[inside].mean()]
                for t in thresholds
            ]
        )
    return curves


if __name__ == "__main__":
    stamp = {**SETTINGS, "lag": LAG, "kernel": KERNEL_MM, "search": SEARCH_MM}
    cache = pickle.loads(RESULTS_FILE.read_bytes()) if RESULTS_FILE.exists() else {}
    if cache.get("settings") != stamp:
        cache = {"settings": stamp, "results": {}}
    results = cache["results"]
    sigma = pickle.loads(STEP9_RESULTS.read_bytes())["sigma"]
    rf, coords = acquire("RF_8_at_two_rings_Hadamard")

    estimates = {}
    for regime, level in zip(REGIMES, (0.0, sigma)):
        received = decode(add_receiver_noise(rf, level), len(events))
        print(f"{regime}: Doppler, 40 projections")
        measured, directions, power, voxels, axes, coherence = measure_projections(
            received, coords, events, ONE_BY_ONE, "fixed petals"
        )
        estimates[STRATEGIES[0], regime] = fit_vectors(measured, directions, power)
        image = measure_projections(
            received, coords, events, ONE_BY_ONE, "fixed petals", directions="image"
        )
        estimates[STRATEGIES[1], regime] = fit_vectors(*image[:3])
        results["gates", regime] = gate_curves(
            measured, directions, power, coherence, voxels
        )
        print(f"{regime}: Doppler, 8 caps summed")
        summed = measure_projections(
            received, coords, events, [range(len(events))], "fixed petals"
        )
        estimates[STRATEGIES[2], regime] = fit_vectors(*summed[:3])
        summed = measure_projections(
            received,
            coords,
            events,
            [range(len(events))],
            "fixed petals",
            directions="image",
        )
        estimates[STRATEGIES[3], regime] = fit_vectors(*summed[:3])
        for name, groups in zip(STRATEGIES[4:6], (PAIRS, FOURS)):
            print(f"{regime}: {name}")
            grouped = measure_projections(
                received, coords, events, groups, "fixed petals", directions="image"
            )
            estimates[name, regime] = fit_vectors(*grouped[:3])
        print(f"{regime}: speckle tracking")
        estimates[STRATEGIES[-1], regime] = speckle_tracking(received, coords)
        for name in STRATEGIES:
            estimate = estimates[name, regime]
            results[name, regime] = {
                **score(*estimate, voxels),
                "centre (%)": 100 * centre_ratio(estimate[0], voxels, "parabolic"),
            }
        RESULTS_FILE.write_bytes(pickle.dumps(cache))

    print(f"\n{'':42s}{'regime':10s} lat SD  bias  centre  precision recall")
    for name in STRATEGIES:
        for regime in REGIMES:
            r = results[name, regime]
            print(
                f"{name:42s}{regime[:9]:10s}"
                f"{np.mean([r[s]['lateral SD'] for s in SEGMENTS]):5.0f}%"
                f"{np.mean([r[s]['bias'] for s in SEGMENTS]):5.0f}%"
                f"{r['centre (%)']:7.0f}%{r['precision (%)']:9.0f}%{r['recall (%)']:7.0f}%"
            )

    # Figure: the gates (precision vs recall), then the strategies.
    fig, axs = plt.subplots(1, 4, figsize=(20, 5.6), layout="constrained")
    gate_colors = (
        COLORS["ink"],
        COLORS["blue"],
        COLORS["orange"],
        COLORS["aqua"],
        COLORS["violet"],
    )
    for ax, regime in zip(axs[:2], REGIMES):
        for (name, curve), color in zip(results["gates", regime].items(), gate_colors):
            ax.plot(curve[:, 1], curve[:, 0], color=color, label=name)
        ax.set(
            xlabel="recall: share of the vessel shown (%)",
            ylabel="precision: shown arrows on flow (%)",
            xlim=(0, 101),
            ylim=(0, 101),
        )
        titled(
            ax,
            f"{'A' if regime == 'no noise' else 'B'}   Which arrows to show? "
            f"{'without' if regime == 'no noise' else 'with'} noise",
            "Each gate swept from lenient (right) to strict (left). Best gate:\n"
            "the curve nearest the top-right corner (all flow, nothing else).",
        )
    axs[1].legend(
        title="gate (40-projection Doppler)",
        loc="lower left",
        fontsize=8.5,
        title_fontsize=8.5,
        frameon=True,
        facecolor=COLORS["surface"],
        edgecolor="none",
    )

    rows = np.arange(len(STRATEGIES))
    strategy_colors = (
        COLORS["blue"],
        COLORS["violet"],
        COLORS["orange"],
        COLORS["red"],
        COLORS["yellow"],
        COLORS["magenta"],
        COLORS["aqua"],
    )
    for regime, filled in zip(REGIMES, (False, True)):
        for row, name, color in zip(rows, STRATEGIES, strategy_colors):
            r = results[name, regime]
            style = {
                "color": color,
                "ms": 10,
                "mfc": color if filled else COLORS["surface"],
                "mew": 1.8,
            }
            axs[2].plot(
                np.mean([r[s]["lateral SD"] for s in SEGMENTS]), row, "o", **style
            )
            axs[2].plot(np.mean([r[s]["bias"] for s in SEGMENTS]), row, "s", **style)
            axs[3].plot(
                r["recall (%)"],
                r["precision (%)"],
                "o",
                label=name if filled else None,
                **style,
            )
    axs[3].legend(loc="lower left", fontsize=8.5)
    axs[2].set_yticks(rows, [s.replace(", ", ",\n", 1) for s in STRATEGIES])
    axs[2].set(xlabel="% of the 0.5 m/s peak speed", ylim=(-0.6, len(rows) - 0.4))
    axs[2].invert_yaxis()
    titled(
        axs[2],
        "C   Error in the vessel core",
        "Circle: random error (lateral SD). Square: systematic\n"
        "error (bias). Filled: with noise; hollow: without.",
    )
    axs[3].set(
        xlabel="recall: share of the vessel shown (%)",
        ylabel="precision: shown arrows on flow (%)",
        xlim=(0, 101),
        ylim=(0, 101),
    )
    titled(
        axs[3],
        "D   Detection with the default gate",
        "Filled: with noise; hollow: without. Top-right is best.",
    )
    fig.suptitle(
        "Vector-flow strategies on one acquisition: 8 caps on two rings, Hadamard, "
        "8-frame Doppler packet",
        x=0.01,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    if SAVE_FIG:
        fig.savefig(FIG_FOLDER / "strategies.png", dpi=150)

    # The strategy with the smallest total error (random + systematic) with noise.
    best = min(
        STRATEGIES,
        key=lambda n: sum(
            results[n, NOISY][s]["lateral SD"] + results[n, NOISY][s]["bias"]
            for s in SEGMENTS
        ),
    )
    print(f"\nLowest total error with noise: {best}")
    save_flow_figures(
        *flow_figures(*estimates[best, NOISY], voxels, axes, f"{best}\n{NOISY}"),
        "_strategies_best",
    )
    # The cleanest map: the most arrows on flow, among strategies showing half the vessel.
    cleanest = max(
        (n for n in STRATEGIES if results[n, NOISY]["recall (%)"] >= 50),
        key=lambda n: results[n, NOISY]["precision (%)"],
    )
    print(f"Fewest false arrows with noise: {cleanest}")
    save_flow_figures(
        *flow_figures(
            *estimates[cleanest, NOISY], voxels, axes, f"{cleanest}\n{NOISY}"
        ),
        "_strategies_cleanest",
    )
