"""
Step 6: test the paper design in simulation, without and with receiver noise.

Seven designs, each pair answering one question of step 5:

- compound or keep apart?  4 central compounded  vs  4 central one by one
- code them?               4 central one by one  vs  4 central Hadamard
- where?                   4 central one by one  vs  4 caps on the best ring
- angles or ensemble?      8 caps on the best ring  vs  4 central compounded over
                           twice the ensemble (both spend the same emissions)
- code 8 too?              8 caps on the best ring, one by one  vs  Hadamard

Receiver noise is white, independent on every channel and sample, and the SAME for
every design: it belongs to the amplifier, not to the sequence. Its level is quoted
where a user would read it, in the step-4 image: the clutter-filtered blood echo
stands BLOOD_SNR_DB above the noise there.

The best ring comes from step 5. The central one-by-one design runs first: its error
without noise measures the speckle term, the extra error with noise the receiver term,
and `best_ring_radius` weighs the two. The ring simulation then checks the prediction.

Every design runs on each phantom of `PHANTOM_SEEDS` (settings.py); the errors are
averaged over them, and their spread says which differences are larger than luck.

    uv run examples/advanced/vector_flow_spiral/step6_compare_transmits.py
"""

import pickle

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import hadamard

from step1_spiral_probe import (
    FIG_FOLDER,
    SAVE_FIG,
    central_caps,
    diverging_transmits,
    make_simulator,
    spiral_positions,
)
from step2_flow_phantom import PEAK_VELOCITY, PRF_EMISSION, build_phantom
from step4_vector_flow import (
    doppler_iq,
    estimate_vectors,
    flow_figures,
    receive_groups,
    save_flow_figures,
    vessel_core,
    vessel_core_errors,
)
from step5_design_the_transmit import (
    BEAM_RADIUS_MM,
    best_ring_radius,
    caps_on_ring,
    ring_sweep_figure,
    transmit_groups,
)
from settings import ENSEMBLE, OUT, PHANTOM_SEEDS, SETTINGS

BLOOD_SNR_DB = 20.0
NOISY = f"blood {BLOOD_SNR_DB:.0f} dB above receiver noise"
REGIMES = ("no noise", NOISY)
RESULTS_FILE = OUT / "transmit_designs.pkl"

positions = spiral_positions()
simulator = make_simulator(positions)
CENTRAL = central_caps(positions)


def acquire(layout, caps, seed, frames=ENSEMBLE, coded=False):
    """Checkpointed RF of `frames` repetitions of one layout, on phantom `seed`.

    A coded acquisition fires every cap at each emission, with the polarities of one
    row of an n x n Hadamard matrix (n = number of caps, a power of 2) as signed
    apodization; the n rows take turns, so one frame is still n emissions.
    """
    events = diverging_transmits(positions, caps)
    fired = events
    if coded:
        fired = [
            {
                "delays": events[0]["delays"],
                "apodization": sum(s * e["apodization"] for s, e in zip(code, events)),
            }
            for code in hadamard(len(events))
        ]
    folder = OUT / f"phantom_{seed}" / f"RF_{layout.replace(' ', '_')}"
    if frames != ENSEMBLE:
        folder = folder.with_name(f"{folder.name}_{frames}_frames")
    scatterers, amplitudes = build_phantom(len(events) * frames, seed)
    print(f"Acquiring '{layout}' on phantom {seed}: {len(events) * frames} emissions")
    rf, coords = simulator.sequence_rf(
        scatterers, amplitudes, fired * frames, out_path=folder
    )
    return rf, coords, events


def decode(coded_rf, n):
    """Back to one cap per image: H^-1 = H^T / n for a Hadamard matrix, frame by frame.

    Exact only if the blood stands still during the n coded emissions of a frame.
    """
    codes = hadamard(n)
    frames = coded_rf.reshape(-1, n, *coded_rf.shape[1:])
    decoded = np.einsum("ij,fi...->fj...", codes, frames) / n
    return decoded.reshape(coded_rf.shape).astype(np.float32)


def receiver_noise_sigma(rf, coords, events):
    """Channel noise that puts the blood BLOOD_SNR_DB above the noise in the step-4 image.

    Beamforming and IQ demodulation are linear, so unit noise is processed once and
    scaled: sigma = sqrt(P_blood / P_unit_noise / 10^(SNR/10)) over the vessel core.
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


def noisy_estimate(rf, coords, events, mode, level):
    """Add receiver noise of std `level` (same seed for every design), decode a coded
    acquisition, and estimate the vectors (velocity, power, residual, voxels, axes)."""
    noise = np.random.default_rng(1).standard_normal(rf.shape, np.float32)
    received = rf + level * noise
    if mode == "hadamard":
        received = decode(received, len(events))
    return estimate_vectors(
        received, coords, events, transmit_groups(len(events), mode)
    )


def evaluate(rf, coords, events, mode, sigma):
    """Errors against the truth, without noise and with the common receiver noise."""
    results = {}
    for regime, level in zip(REGIMES, (0.0, sigma)):
        velocity, _, _, voxels, _ = noisy_estimate(rf, coords, events, mode, level)
        results[regime] = vessel_core_errors(velocity, voxels)
    return results


def lateral_sd(result):
    return result["SD (% of peak)"][:2].mean()


# Results remember the settings they came from, and start over when those change.
stamp = {**SETTINGS, "blood SNR (dB)": BLOOD_SNR_DB}
cache = pickle.loads(RESULTS_FILE.read_bytes()) if RESULTS_FILE.exists() else {}
if cache.get("settings") != stamp:
    first = acquire("4 central", CENTRAL, PHANTOM_SEEDS[0])
    cache = {"settings": stamp, "noise sigma": receiver_noise_sigma(*first), "runs": {}}
emissions_per_frame, per_phantom, recipes = {}, {}, {}


def run(name, layout, caps, mode, frames=ENSEMBLE):
    """Simulate one design on every phantom; return the errors averaged over them."""
    emissions_per_frame[name] = (len(caps), frames)
    recipes[name] = (layout, caps, mode, frames)
    runs = cache["runs"].setdefault(name, {})
    for seed in PHANTOM_SEEDS:
        if seed not in runs:
            rf, coords, events = acquire(layout, caps, seed, frames, mode == "hadamard")
            runs[seed] = evaluate(rf, coords, events, mode, cache["noise sigma"])
            RESULTS_FILE.write_bytes(pickle.dumps(cache))
    per_phantom[name] = [runs[seed] for seed in PHANTOM_SEEDS]
    return {
        regime: {
            metric: np.mean([r[regime][metric] for r in per_phantom[name]], axis=0)
            for metric in per_phantom[name][0][regime]
        }
        for regime in REGIMES
    }


results = {}
results["4 central, compounded"] = run(
    "4 central, compounded", "4 central", CENTRAL, "compounded"
)
pilot = results["4 central, one by one"] = run(
    "4 central, one by one", "4 central", CENTRAL, "one by one"
)
results["4 central, Hadamard"] = run(
    "4 central, Hadamard", "4 central Hadamard", CENTRAL, "hadamard"
)
speckle_sd = lateral_sd(pilot["no noise"])
receiver_sd = np.sqrt(max(lateral_sd(pilot[NOISY]) ** 2 - speckle_sd**2, 0.0))
ring_radius, predicted_sd = best_ring_radius(speckle_sd, receiver_sd)
for count in (4, 8):
    name = f"{count} on a {ring_radius:.0f} mm ring, one by one"
    results[name] = run(
        name,
        f"{count} ring {ring_radius:.0f} mm",
        caps_on_ring(count, ring_radius),
        "one by one",
    )
# Same 8 caps, Hadamard-coded: 8 directions and sqrt(8) more SNR, if the blood holds
# still for the 8 coded emissions (0.8 ms, 0.4 mm at the peak velocity).
results[f"8 on a {ring_radius:.0f} mm ring, Hadamard"] = run(
    f"8 on a {ring_radius:.0f} mm ring, Hadamard",
    f"8 ring {ring_radius:.0f} mm Hadamard",
    caps_on_ring(8, ring_radius),
    "hadamard",
)
long_ensemble = f"4 central, compounded, {2 * ENSEMBLE} frames"
results[long_ensemble] = run(
    long_ensemble, "4 central", CENTRAL, "compounded", 2 * ENSEMBLE
)
ring = results[f"4 on a {ring_radius:.0f} mm ring, one by one"]
print(
    f"\nCentral design: speckle {speckle_sd:.1f} %, receiver noise {receiver_sd:.1f} %"
    f" -> best ring {ring_radius:.0f} mm, predicted lateral SD {predicted_sd:.1f} %,"
    f" simulated {lateral_sd(ring[NOISY]):.1f} %"
)

print(f"\nMean of {len(PHANTOM_SEEDS)} phantom(s); +- = spread between phantoms")
for regime in REGIMES:
    print(f"\n{regime}")
    print(f"{'design':36s} bias/SD vx, vy, vz (%)       lateral SD    direction (deg)")
    for name, result in results.items():
        bias, sd = result[regime]["bias (% of peak)"], result[regime]["SD (% of peak)"]
        angle = result[regime]["direction error (deg)"]
        spread = np.std([lateral_sd(r[regime]) for r in per_phantom[name]])
        print(
            f"{name:36s} "
            + "  ".join(f"{b:+5.1f}/{s:4.1f}" for b, s in zip(bias, sd))
            + f"   {lateral_sd(result[regime]):5.1f} +- {spread:4.1f}"
            + f"   {angle[0]:4.1f} +- {angle[1]:4.1f}"
        )

COMPONENTS = {
    "vx (lateral)": "#257de0",
    "vy (lateral)": "#f47230",
    "vz (axial)": "#00b894",
}
plt.rcParams.update(
    {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
)
labels = [
    f"{name}\n{n * frames} emissions, {PRF_EMISSION / n:.0f} volumes/s"
    for name, (n, frames) in emissions_per_frame.items()
]
rows = np.arange(len(labels))
fig, axs = plt.subplots(
    2,
    2,
    figsize=(13, 11),
    sharey=True,
    sharex="col",  # same scale with and without noise, so the rows compare directly
    width_ratios=[3, 1],
    layout="constrained",
)
for (velocity_ax, angle_ax), regime in zip(axs, REGIMES):
    shown = [results[name][regime] for name in emissions_per_frame]
    velocity_ax.axvline(0, color="#191919", lw=1.2, zorder=0)
    for k, color in enumerate(COMPONENTS.values()):
        velocity_ax.errorbar(
            [r["bias (% of peak)"][k] for r in shown],
            rows + 0.22 * (k - 1),
            xerr=[r["SD (% of peak)"][k] for r in shown],
            fmt="o",
            ms=6,
            color=color,
            elinewidth=2.2,
            capsize=3,
        )
    velocity_ax.set_xlabel("velocity error: bias ± SD (% of peak velocity)")
    velocity_ax.set_title(regime, loc="left", fontweight="bold")
    angle_ax.barh(
        rows,
        [r["direction error (deg)"][0] for r in shown],
        xerr=[r["direction error (deg)"][1] for r in shown],
        height=0.5,
        color="#9aa4b2",
        error_kw={"ecolor": "#555555", "capsize": 3},
    )
    angle_ax.set_xlabel("direction error: mean ± SD (deg)")
    angle_ax.set_xlim(left=0)
    for ax in (velocity_ax, angle_ax):
        ax.grid(axis="x", color="#e6e6e6")
        for row in rows[1::2]:
            ax.axhspan(row - 0.5, row + 0.5, color="#f4f5f7", zorder=-1)
axs[0, 0].set_yticks(rows, labels, fontsize=9)
axs[0, 0].set_ylim(rows[-1] + 0.5, -0.5)
fig.legend(
    [plt.Line2D([], [], color=c, marker="o", lw=2.2) for c in COMPONENTS.values()]
    + [plt.Line2D([], [], color="#191919", lw=1.2)],
    [*COMPONENTS, "truth (0 % error)"],
    loc="outside lower center",
    ncols=4,
    frameon=False,
)
fig.suptitle(
    "Which transmit design measures the 3-D blood velocity best?\n"
    f"Per-voxel errors over the vessel core, mean of {len(PHANTOM_SEEDS)} phantom(s)"
    f" (peak velocity {PEAK_VELOCITY * 100:.0f} cm/s). Closer to 0 and shorter is better.",
    fontsize=12,
)

groups = receive_groups(positions)
group_colors = ["#9aa4b2", "#257de0", "#f47230", "#00b894", "#6a4ce2"]
layouts = {
    "4 central\n(compounded, one by one or Hadamard)": CENTRAL,
    f"4 on the best ring ({ring_radius:.0f} mm)": caps_on_ring(4, ring_radius),
    f"8 on the best ring ({ring_radius:.0f} mm)\n(one by one or Hadamard)": caps_on_ring(
        8, ring_radius
    ),
}
layout_fig, layout_axs = plt.subplots(
    1, 3, figsize=(15, 5.6), sharey=True, layout="constrained"
)
for ax, (title, caps) in zip(layout_axs, layouts.items()):
    for (label, listening), color in zip(groups.items(), group_colors):
        ax.scatter(
            *positions[listening, :2].T, s=10, color=color, label=f"receive: {label}"
        )
    ax.scatter(
        *positions[caps, :2].T, s=160, c="#191919", marker="*", label="transmitting cap"
    )
    for radius, style, color, label in [
        (
            BEAM_RADIUS_MM,
            "--",
            "#666666",
            "caps inside see the vessel\nwithin -6 dB of their beam",
        ),
        (ring_radius, "-", "#e0245e", f"best ring at {BLOOD_SNR_DB:.0f} dB blood SNR"),
    ]:
        ax.add_patch(
            plt.Circle((0, 0), radius, fill=False, ls=style, color=color, label=label)
        )
    ax.set(title=title, xlabel="x on the probe (mm)", aspect="equal")
    ax.spines[["top", "right"]].set_visible(False)
layout_axs[0].set_ylabel("y on the probe (mm)")
layout_fig.legend(
    *layout_axs[0].get_legend_handles_labels(),
    loc="outside right center",
    frameon=False,
)
layout_fig.suptitle(
    "Transmit layouts (probe seen from above): stars fire, "
    "colours are the five receive groups",
    fontsize=13,
)

sweep_fig = ring_sweep_figure((speckle_sd, receiver_sd, NOISY))

if SAVE_FIG:
    fig.savefig(FIG_FOLDER / "transmit_comparison.png", dpi=150)
    layout_fig.savefig(FIG_FOLDER / "transmit_designs.png", dpi=150)
    sweep_fig.savefig(FIG_FOLDER / "ring_radius_sweep.png", dpi=150)
else:
    plt.show()

# The best and worst design at realistic SNR, seen in 3-D on the first phantom. Their
# RF is already on disk, so this only re-runs the beamforming.
ranking = sorted(results, key=lambda name: lateral_sd(results[name][NOISY]))
for suffix, name in [("_best", ranking[0]), ("_worst", ranking[-1])]:
    layout, caps, mode, frames = recipes[name]
    rf, coords, events = acquire(
        layout, caps, PHANTOM_SEEDS[0], frames, mode == "hadamard"
    )
    estimate = noisy_estimate(rf, coords, events, mode, cache["noise sigma"])
    label = f"{name}, {NOISY} ({suffix[1:]} design)"
    save_flow_figures(*flow_figures(*estimate, label), suffix)
