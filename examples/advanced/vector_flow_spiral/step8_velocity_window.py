"""
Step 8: which speeds can the sequence measure, and which lever widens that window?

Doppler reads each projection from the phase turned between frames, so every
acquisition measures projected speeds only inside a window:

- the top is aliasing: past v_N = c PRF / (4 f lag) the phase wraps and the sign flips;
- the bottom is the clutter filter: subtracting the slow-time mean of N frames removes
  every Doppler shift slower than about PRF/N, so a slow projection is cut with the
  tissue. A tilted vessel projects only part of its speed on each direction, so
  projections can sit at the bottom edge even when the flow is fast.

Inside the window, the velocity noise is the phase noise scaled by c PRF / (4 pi f lag):
a lower PRF or a longer lag turns more phase for the same speed (less noise) but lowers
v_N. The levers, each with a design that isolates it:

- Frame rate: 4 central caps with one idle slot per frame has the frame rate of 5 caps
  without the 5th cap's energy or speckle look. Against "4 central" and "5 central" it
  tells whether the 5th cap helped by its emission or by slowing the frame rate.
- Lag: the lag-2 estimate of the same data (processing only).
- Clutter filter: the same phantom without tissue, processed without wall filter (an
  ideal clutter filter). The gap to the filtered design is what the filter costs.
- Energy: Hadamard coding fires every cap at every emission with +-1 polarities and
  decodes one image per cap afterwards: sqrt(n) more SNR at the same frame rate. Any
  set of caps can be coded, provided their number is a power of 2, so the spread
  layouts are coded here: 4 caps on the 1/2-cone ring, and 8 on two rings.

All designs receive with the fixed petals and fit with the power-weighted least squares
(the step-7 choice). One phantom: the ranking is a characterization, not a finding,
until more phantoms show the spread.

    uv run examples/advanced/vector_flow_spiral/step8_velocity_window.py
"""

import pickle
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np

from step1_spiral_probe import (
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
    SEGMENTS,
    add_receiver_noise,
    fit_vectors,
    measure_projections,
    receiver_noise_sigma,
    score,
    true_velocity,
    velocity_window,
    vessel_core,
)
from step5_design_the_transmit import BEAM_RADIUS_MM, ECHO_FREQUENCY_HZ, caps_on_ring
from settings import ENSEMBLE, OUT, PHANTOM_SEEDS, SETTINGS

NOISY = f"blood {BLOOD_SNR_DB:.0f} dB above receiver noise"
REGIMES = ("no noise", NOISY)
LAGS = (1, 2)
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
    "4 central + idle slot": Design(CENTRAL, "RF_4_central_idle_slot", slots=5),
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
    """Checkpointed RF of `ENSEMBLE` frames of one design.

    Idle slots: the phantom is built for every emission period and the idle ones are
    dropped, so the blood keeps moving while nothing fires. Tissue-free: the tissue
    keeps its place but gets zero echo, so the time grid matches the full phantom.
    """
    events = diverging_transmits(positions, design.caps)
    fired = hadamard_coded(events) if design.coded else events
    slots = design.slots or len(events)
    scatterers, amplitudes = build_phantom(slots * ENSEMBLE)
    scatterers = scatterers[np.arange(slots * ENSEMBLE) % slots < len(events)]
    if design.tissue_free:
        still = np.all(scatterers == scatterers[:1], axis=(0, 2))
        amplitudes = np.where(still, 0, amplitudes).astype(np.float32)
    print(f"RF of {design.folder}: {len(events) * ENSEMBLE} emissions")
    rf, coords = make_simulator(positions).sequence_rf(
        scatterers,
        amplitudes,
        fired * ENSEMBLE,
        out_path=OUT / f"phantom_{PHANTOM_SEEDS[0]}" / design.folder,
    )
    return rf, coords, events


def doppler_prf(design):
    return PRF_EMISSION / (design.slots or len(design.caps))


# Results remember the settings they came from, and start over when those change.
stamp = {
    **SETTINGS,
    "blood SNR (dB)": BLOOD_SNR_DB,
    "designs": {k: (v.caps.tolist(), *v[1:]) for k, v in DESIGNS.items()},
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
        for lag in LAGS:
            if (name, regime, lag) in results:
                continue
            print(f"{name}, {regime}, lag {lag}")
            measured, directions, power, voxels, _ = measure_projections(
                received,
                coords,
                events,
                one_by_one,
                "fixed petals",
                design.slots,
                lag,
                not design.tissue_free,
            )
            results[name, regime, lag] = score(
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


print(
    f"\n{'design':46s}{'PRF':>7s}{'window lag 1':>15s}{'lag 2':>7s}"
    f"{'proj. speed':>17s}{'below':>7s}   lateral SD shallow/middle/deep (lag 1 | lag 2)"
)
for name, design in DESIGNS.items():
    prf = doppler_prf(design)
    low, high = velocity_window(prf, ECHO_FREQUENCY_HZ, 1, not design.tissue_free)
    _, high2 = velocity_window(prf, ECHO_FREQUENCY_HZ, 2, not design.tissue_free)
    speeds = results[name, "projected speeds"]
    p10, p50, p90 = np.percentile(speeds, [10, 50, 90])
    sd = " | ".join(
        "/".join(f"{results[name, NOISY, lag][s]['lateral SD']:.0f}" for s in SEGMENTS)
        for lag in LAGS
    )
    print(
        f"{name:46s}{prf / 1e3:5.2f}k {low:5.2f}-{high:4.2f} {high2:5.2f}"
        f"  {p50:.2f} ({p10:.2f}-{p90:.2f}) {100 * np.mean(speeds < low):4.0f}%"
        f"   {sd}"
    )

# Left: each design's window (grey) and the projected speeds it must read (blue).
# Middle and right: velocity noise and bias, mean along the tube, at both lags.
names = list(DESIGNS)
rows = np.arange(len(names))[::-1]
fig, axs = plt.subplots(
    1, 3, figsize=(17, 6.5), layout="constrained", sharey=True, width_ratios=[1.3, 1, 1]
)
for row, name in zip(rows, names):
    design = DESIGNS[name]
    low, high = velocity_window(
        doppler_prf(design), ECHO_FREQUENCY_HZ, 1, not design.tissue_free
    )
    axs[0].plot([max(low, 0.02), high], [row, row], color="#c9ced6", lw=10)
    p10, p50, p90 = np.percentile(results[name, "projected speeds"], [10, 50, 90])
    axs[0].plot([p10, p90], [row, row], color="#257de0", lw=3)
    axs[0].plot(p50, row, "o", color="#257de0")
axs[0].set(
    xscale="log",
    xlim=(0.02, 3),
    xlabel="projected speed (m/s)",
    title="Window (grey: clutter edge to aliasing, lag 1)\n"
    "and the projected speeds in the core (blue: 10-90 %)",
)
for col, metric, title in [
    (1, "lateral SD", "Lateral velocity noise"),
    (2, "bias", "Bias (size of the mean error vector)"),
]:
    for lag, offset, color in [(1, 0.17, "#191919"), (2, -0.17, "#f47230")]:
        for regime, filled in [(NOISY, True), ("no noise", False)]:
            values = [mean_along(results[n, regime, lag], metric) for n in names]
            axs[col].plot(
                values,
                rows + offset,
                "o" if filled else "D",
                mfc=color if filled else "none",
                color=color,
                ls="",
                label=f"lag {lag}, {'with noise' if filled else 'no noise'}",
            )
    axs[col].set(xlabel=f"{metric}, mean along the tube (% of peak)", title=title)
axs[1].legend(frameon=False, fontsize=8)
axs[0].set_yticks(rows, names)
for ax in axs:
    ax.grid(color="#e6e6e6")
fig.suptitle(
    f"The velocity window and its levers (fixed petals, power-weighted fit; {NOISY})",
    fontsize=13,
)

if SAVE_FIG:
    fig.savefig(FIG_FOLDER / "velocity_window.png", dpi=150)
else:
    plt.show()
