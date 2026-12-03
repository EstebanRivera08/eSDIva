"""
Step 8: which speeds can the sequence measure, and which lever widens that range?

Doppler reads each projection from the echo phase turned between frames (the Kasai
estimator, step 4), so every acquisition measures projected speeds only inside a
window:

- top, the Nyquist velocity c PRF / (4 f): past it the phase turns more than half a
  cycle per frame, wraps, and the sign flips (aliasing);
- bottom, the clutter-filter cutoff: the filter removes the still tissue, and with it
  every echo whose phase turns too slowly over the packet, about PRF / (2N) for N
  frames. A tilted vessel projects only part of its speed on each direction, so some
  projections sit near the cutoff even when the flow is fast.

Inside the window, the velocity noise is the phase noise scaled by c PRF / (4 pi f): a
lower frame rate turns more phase for the same speed (less noise) but lowers the
Nyquist velocity. The levers, each with a design that isolates it:

- Frame rate: 4 central caps with one idle slot per frame has the frame rate of 5 caps
  without the 5th cap's energy or speckle look. Against "4 central" and "5 central" it
  tells whether the 5th cap helped by its emission or by slowing the frame rate.
- Clutter filter: mean subtraction against SVD (processing only), and the same phantom
  without tissue processed with no filter at all: an ideal clutter filter. The gap to
  the ideal is what the filter costs.
- Energy: Hadamard coding fires every cap at every emission with +-1 polarities and
  decodes one image per cap afterwards: sqrt(n) more SNR at the same frame rate. Any
  set of caps can be coded, provided their number is a power of 2, so the spread
  layouts are coded here: 4 caps on the 1/2-cone ring, and 8 on two rings.

All designs receive with the fixed petals and fit with the power-weighted least squares
(the step-7 choice). The design with the lowest error is drawn along and across the
vessel. One phantom: the ranking is a characterization, not a finding, until more
phantoms show the spread.

    uv run examples/advanced/vector_flow_spiral/step8_velocity_window.py
"""

import pickle
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np

from step1_spiral_probe import (
    COLORS,
    FIG_FOLDER,
    SAVE_FIG,
    central_caps,
    decode,
    diverging_transmits,
    hadamard_coded,
    make_simulator,
    spiral_positions,
)
from step2_flow_phantom import PRF_EMISSION, build_phantom
from step4_vector_flow import (
    BLOOD_SNR_DB,
    CLUTTER_FILTERS,
    SEGMENTS,
    add_receiver_noise,
    fit_vectors,
    flow_figures,
    measure_projections,
    receiver_noise_sigma,
    save_flow_figures,
    score,
    true_velocity,
    velocity_window,
    vessel_core,
)
from step5_design_the_transmit import BEAM_RADIUS_MM, ECHO_FREQUENCY_HZ, caps_on_ring
from settings import PACKET, OUT, PHANTOM_SEEDS, SETTINGS

NOISY = f"blood {BLOOD_SNR_DB:.0f} dB above receiver noise"
REGIMES = ("no noise", NOISY)
RESULTS_FILE = OUT / "velocity_window.pkl"

positions = spiral_positions()
CENTRAL = central_caps(positions)
CENTRE = central_caps(positions, 1)
RING_HALF = caps_on_ring(4, BEAM_RADIUS_MM / 2)
RING_THREE_QUARTER = caps_on_ring(4, 0.75 * BEAM_RADIUS_MM, rotation_deg=45)


class Design(NamedTuple):
    caps: np.ndarray
    folder: str  # RF checkpoint, shared with step 7 where the acquisition is the same
    slots: int | None = None  # emission periods per frame, when some are idle
    coded: bool = False  # Hadamard-coded firing, decoded before beamforming
    tissue_free: bool = False  # no tissue, so no wall filter: an ideal clutter filter


DESIGNS = {
    "4 central": Design(CENTRAL, "RF_4_central"),
    "4 central + 1 idle slot per frame": Design(
        CENTRAL, "RF_4_central_idle_slot", slots=5
    ),
    "5 central": Design(central_caps(positions, 5), "RF_5_central"),
    "4 central, ideal clutter filter": Design(
        CENTRAL, "RF_4_central_tissue_free", tissue_free=True
    ),
    "centre + 4 at 1/2 cone": Design(
        np.concatenate([CENTRE, RING_HALF]), "RF_centre_4_at_16_mm"
    ),
    "centre + 4 at 1/2 cone, ideal clutter filter": Design(
        np.concatenate([CENTRE, RING_HALF]),
        "RF_centre_4_at_16_mm_tissue_free",
        tissue_free=True,
    ),
    "4 at 1/2 cone": Design(RING_HALF, "RF_4_at_half_cone"),
    "4 at 1/2 cone, Hadamard": Design(
        RING_HALF, "RF_4_at_half_cone_Hadamard", coded=True
    ),
    "8 at 1/2 + 3/4 cone": Design(
        np.concatenate([RING_HALF, RING_THREE_QUARTER]), "RF_8_at_two_rings"
    ),
    "8 at 1/2 + 3/4 cone, Hadamard": Design(
        np.concatenate([RING_HALF, RING_THREE_QUARTER]),
        "RF_8_at_two_rings_Hadamard",
        coded=True,
    ),
}


def acquire(design):
    """Checkpointed RF of `PACKET` frames of one design.

    Idle slots: the phantom is built for every emission period and the idle ones are
    dropped, so the blood keeps moving while nothing fires. Tissue-free: the tissue
    keeps its place but gets zero echo, so the time grid matches the full phantom.
    """
    events = diverging_transmits(positions, design.caps)
    fired = hadamard_coded(events) if design.coded else events
    slots = design.slots or len(events)
    scatterers, amplitudes = build_phantom(slots * PACKET)
    scatterers = scatterers[np.arange(slots * PACKET) % slots < len(events)]
    if design.tissue_free:
        still = np.all(scatterers == scatterers[:1], axis=(0, 2))
        amplitudes = np.where(still, 0, amplitudes).astype(np.float32)
    print(f"RF of {design.folder}: {len(events) * PACKET} emissions")
    rf, coords = make_simulator(positions).sequence_rf(
        scatterers,
        amplitudes,
        fired * PACKET,
        out_path=OUT / f"phantom_{PHANTOM_SEEDS[0]}" / design.folder,
    )
    return rf, coords, events


def doppler_prf(design):
    return PRF_EMISSION / (design.slots or len(design.caps))


def clutter_filters(design):
    """Mean subtraction and SVD; none at all when the phantom has no tissue."""
    return [None] if design.tissue_free else list(CLUTTER_FILTERS)


# Results remember the settings they came from, and start over when those change.
stamp = {
    **SETTINGS,
    "blood SNR (dB)": BLOOD_SNR_DB,
    "designs": {k: (v.caps.tolist(), *v[1:]) for k, v in DESIGNS.items()},
    "estimator": "Kasai",
}
cache = pickle.loads(RESULTS_FILE.read_bytes()) if RESULTS_FILE.exists() else {}
if cache.get("settings") != stamp:
    cache = {"settings": stamp, "results": {}}
results = cache["results"]
sigma = None  # one amplifier for every design: set on "4 central"
for name, design in DESIGNS.items():
    rf, coords, events = acquire(design)
    sigma = sigma or receiver_noise_sigma(rf, coords, events)
    one_by_one = [[i] for i in range(len(events))]
    for regime, level in zip(REGIMES, (0.0, sigma)):
        received = add_receiver_noise(rf, level)
        if design.coded:
            received = decode(received, len(events))
        for clutter in clutter_filters(design):
            if (name, regime, clutter) in results:
                continue
            print(f"{name}, {regime}, clutter filter {clutter}")
            measured, directions, power, voxels, *_ = measure_projections(
                received,
                coords,
                events,
                one_by_one,
                "fixed petals",
                design.slots,
                clutter,
            )
            results[name, regime, clutter] = score(
                *fit_vectors(measured, directions, power), voxels
            )
            if (name, "projected speeds") not in results:
                # The speed each projection should read in the core: where it falls
                # in the window decides whether it aliases or is filtered away.
                core = vessel_core(voxels)
                truth = true_velocity(voxels)[core]
                projected = np.abs(directions[core] @ truth[..., None])[..., 0]
                results[name, "projected speeds"] = projected[power[core] > 0]
            RESULTS_FILE.write_bytes(pickle.dumps(cache))


def mean_along(result, metric):
    return np.mean([result[s][metric] for s in SEGMENTS])


def window(design):
    return velocity_window(
        doppler_prf(design), ECHO_FREQUENCY_HZ, None if design.tissue_free else "mean"
    )


print(
    f"\n{'design':46s}{'PRF':>7s}{'window (m/s)':>14s}{'projected speed':>21s}"
    f"{'below':>7s}   lateral SD shallow/middle/deep, per clutter filter"
)
for name, design in DESIGNS.items():
    low, high = window(design)
    speeds = results[name, "projected speeds"]
    p10, p50, p90 = np.percentile(speeds, [10, 50, 90])
    sd = " | ".join(
        f"{c}: "
        + "/".join(f"{results[name, NOISY, c][s]['lateral SD']:.0f}" for s in SEGMENTS)
        for c in clutter_filters(design)
    )
    print(
        f"{name:46s}{doppler_prf(design) / 1e3:5.2f}k {low:5.2f}-{high:4.2f}"
        f"  {p50:.2f} ({p10:.2f}-{p90:.2f}) {100 * np.mean(speeds < low):4.0f}%   {sd}"
    )

# A: each design's window and the speeds it must read. B and C: random and systematic
# error, mean along the tube, for each clutter filter, with and without receiver noise.
names = list(DESIGNS)
rows = np.arange(len(names))[::-1]
filter_style = {
    "mean": (COLORS["blue"], "mean subtraction"),
    "SVD": (COLORS["orange"], "SVD (1 component)"),
    None: (COLORS["aqua"], "ideal: no tissue, no filter"),
}
fig, axs = plt.subplots(
    1, 3, figsize=(17, 7.8), layout="constrained", sharey=True, width_ratios=[1.4, 1, 1]
)
for row, name in zip(rows, names):
    low, high = window(DESIGNS[name])
    speeds = results[name, "projected speeds"]
    axs[0].plot(
        [max(low, 0.02), high],
        [row, row],
        color=COLORS["grid"],
        lw=14,
        solid_capstyle="round",
    )
    p10, p50, p90 = np.percentile(speeds, [10, 50, 90])
    axs[0].plot(
        [p10, p90], [row, row], color=COLORS["blue"], lw=3, solid_capstyle="round"
    )
    axs[0].plot(p50, row, "o", color=COLORS["blue"], ms=7, mec=COLORS["surface"])
    if low > 0:
        axs[0].text(
            high * 1.12,
            row,
            f"{100 * np.mean(speeds < low):.0f} % below cutoff",
            va="center",
            color=COLORS["muted"],
            fontsize=9,
        )
axs[0].set(
    xscale="log",
    xlim=(0.02, 6),
    xlabel="speed projected on one Doppler direction (m/s, log scale)",
    title="A   Which speeds can each sequence measure?",
)
axs[0].text(
    0.0,
    -0.13,
    "Grey bar: measurable range, from the clutter-filter cutoff (slower echoes are\n"
    "removed with the tissue) to the Nyquist velocity (faster ones alias).\n"
    "Blue: the speeds the vessel core shows to each projection (10-90 %, dot = median).",
    transform=axs[0].transAxes,
    va="top",
    color=COLORS["muted"],
    fontsize=9,
)
for col, metric, title, note in [
    (
        1,
        "lateral SD",
        "B   Random error (lateral SD)",
        "Spread of the measured lateral velocity\naround its own mean: noise that a longer\n"
        "packet or more angles average down.",
    ),
    (
        2,
        "bias",
        "C   Systematic error (bias)",
        "Length of the mean error vector\n(measured minus true): an offset that\n"
        "averaging does not remove.",
    ),
]:
    for name, row in zip(names, rows):
        design = DESIGNS[name]
        options = clutter_filters(design)
        for k, clutter in enumerate(options):
            color, _ = filter_style[clutter]
            offset = 0.15 * (k - (len(options) - 1) / 2)
            for regime, filled in [(NOISY, True), ("no noise", False)]:
                axs[col].plot(
                    mean_along(results[name, regime, clutter], metric),
                    row - offset,
                    "o",
                    ms=8,
                    color=color,
                    mfc=color if filled else COLORS["surface"],
                    mew=1.6,
                )
    axs[col].set(
        xlabel="% of the peak flow speed",
        title=title,
        xlim=(0, None),
    )
    axs[col].text(
        0.0,
        -0.13,
        note,
        transform=axs[col].transAxes,
        va="top",
        color=COLORS["muted"],
        fontsize=9,
    )
handles = [
    plt.Line2D([], [], ls="", marker="o", ms=8, color=c, label=f"filter: {label}")
    for c, label in filter_style.values()
] + [
    plt.Line2D(
        [],
        [],
        ls="",
        marker="o",
        ms=8,
        color=COLORS["muted"],
        label=f"with noise ({NOISY})",
    ),
    plt.Line2D(
        [],
        [],
        ls="",
        marker="o",
        ms=8,
        color=COLORS["muted"],
        mfc=COLORS["surface"],
        mew=1.6,
        label="without receiver noise",
    ),
]
fig.legend(handles=handles, loc="outside lower center", ncols=5, fontsize=9.5)
axs[0].set_yticks(rows, names)
axs[0].tick_params(axis="y", length=0, labelcolor=COLORS["ink"])
for ax in axs:
    ax.grid(axis="y", visible=False)
fig.suptitle(
    "The velocity window and its levers  (8-frame Doppler packet, fixed receive petals, "
    "power-weighted fit)",
    x=0.01,
    ha="left",
    fontsize=14,
    fontweight="bold",
)

if SAVE_FIG:
    fig.savefig(FIG_FOLDER / "velocity_window.png", dpi=150)

# The design with the lowest random error with noise, seen along and across the vessel.
best, clutter = min(
    (
        (n, c)
        for n, d in DESIGNS.items()
        if not d.tissue_free
        for c in clutter_filters(d)
    ),
    key=lambda nc: mean_along(results[nc[0], NOISY, nc[1]], "lateral SD"),
)
design = DESIGNS[best]
rf, coords, events = acquire(design)
received = add_receiver_noise(rf, sigma)
if design.coded:
    received = decode(received, len(events))
measured, directions, power, voxels, axes, _ = measure_projections(
    received,
    coords,
    events,
    [[i] for i in range(len(events))],
    "fixed petals",
    design.slots,
    clutter,
)
save_flow_figures(
    *flow_figures(
        *fit_vectors(measured, directions, power),
        voxels,
        axes,
        f"Lowest-error design: {best}\n{filter_style[clutter][1]} clutter filter, {NOISY}",
    ),
    "_velocity_window_best",
)
