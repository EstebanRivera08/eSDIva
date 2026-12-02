"""
Step 7: which transmit layout, receive apertures and fit measure the vector best?

A projection points along (a_tx + a_rx)/2, so transmit and receive share the angle
diversity and must be chosen together. This is the full-simulation counterpart of the
step-5 paper sweep: every effect the paper model leaves out (receive directivity,
resolution, speckle correlation, clutter filter, motion, position along the tube) is in.

Transmit layouts, each cap fired on its own:

- 4 central caps (the step-3 RF): almost one source, so the angles come from receive.
- 5 central caps: the control. Same emission count as the rings, no spread, so it
  separates "more emissions" from "more angle".
- the centre cap + 4 caps on a ring, at 1/4, 1/2, 3/4 and 1 times the radius the cap
  beam (-6 dB) covers at the vessel depth. Wider: a_tx tilts more, but the vessel sits
  further out in each ring cap's beam, so less energy reaches it.

Receive, for each layout (beamforming only: a new receive scheme costs no simulation):

- fixed petals: centre + four petals, every cap summed for every voxel;
- petals, 33 deg cone: each voxel keeps only the caps inside the cap beam's -6 dB edge
  (fewer deaf caps adding noise, but fewer caps adding signal);
- around the source: a disc of caps around the firing cap, so only spread transmits
  give it angles.

Fit: least squares, or power-weighted (each projection counts by its flow power, a
proxy for its SNR).

The score splits the tube in thirds (shallow, middle, deep) so a position dependence
shows, and counts detection over the whole volume: precision (shown arrows that are
real flow) and recall (vessel that shows flow). Each runs without noise (speckle only)
and with the common receiver noise of step 6.

What this cannot tell: one phantom, one ensemble length. A difference smaller than the
spread between phantoms (add seeds in settings.py) is not a finding.

    uv run examples/advanced/vector_flow_spiral/step7_receive_and_estimator.py
"""

import pickle

import matplotlib.pyplot as plt
import numpy as np

from step1_spiral_probe import (
    FIG_FOLDER,
    SAVE_FIG,
    central_caps,
    diverging_transmits,
    make_simulator,
    spiral_positions,
)
from step2_flow_phantom import build_phantom
from step4_vector_flow import (
    BLOOD_SNR_DB,
    ESTIMATORS,
    RECEIVE_SCHEMES,
    SEGMENTS,
    add_receiver_noise,
    fit_vectors,
    measure_projections,
    receiver_noise_sigma,
    score,
)
from step5_design_the_transmit import BEAM_RADIUS_MM, caps_on_ring
from settings import ENSEMBLE, OUT, PHANTOM_SEEDS, SETTINGS

NOISY = f"blood {BLOOD_SNR_DB:.0f} dB above receiver noise"
REGIMES = ("no noise", NOISY)
RESULTS_FILE = OUT / "receive_and_estimator.pkl"
RING_FRACTIONS = (0.25, 0.5, 0.75, 1.0)  # of the cap beam's radius at the vessel

positions = spiral_positions()
CENTRE = central_caps(positions, 1)
RING_RADII_MM = {f: f * BEAM_RADIUS_MM for f in RING_FRACTIONS}
TRANSMIT_LAYOUTS = {
    "4 central": central_caps(positions),
    "5 central": central_caps(positions, 5),
    **{
        f"centre + 4 at {r:.0f} mm": np.concatenate([CENTRE, caps_on_ring(4, r)])
        for r in RING_RADII_MM.values()
    },
}


def acquire(layout):
    """Checkpointed RF of `ENSEMBLE` frames of one layout, each cap fired on its own.
    The "4 central" folder is step 3's, so its RF is reused, not simulated again."""
    events = diverging_transmits(positions, TRANSMIT_LAYOUTS[layout])
    name = layout.replace("+ ", "").replace(" ", "_")
    folder = OUT / f"phantom_{PHANTOM_SEEDS[0]}" / f"RF_{name}"
    scatterers, amplitudes = build_phantom(len(events) * ENSEMBLE)
    print(f"RF of '{layout}': {len(events) * ENSEMBLE} emissions")
    rf, coords = make_simulator(positions).sequence_rf(
        scatterers, amplitudes, events * ENSEMBLE, out_path=folder
    )
    return rf, coords, events


# Results remember the settings they came from, and start over when those change.
stamp = {
    **SETTINGS,
    "blood SNR (dB)": BLOOD_SNR_DB,
    "layouts": {k: v.tolist() for k, v in TRANSMIT_LAYOUTS.items()},
    "schemes": RECEIVE_SCHEMES,
}
cache = pickle.loads(RESULTS_FILE.read_bytes()) if RESULTS_FILE.exists() else {}
if cache.get("settings") != stamp:
    cache = {"settings": stamp, "results": {}}
results = cache["results"]
sigma = None  # one amplifier for every design: set on the first layout
for layout in TRANSMIT_LAYOUTS:  # "4 central" first: it sets the noise level
    rf, coords, events = acquire(layout)
    sigma = sigma or receiver_noise_sigma(rf, coords, events)
    one_by_one = [[i] for i in range(len(events))]
    for regime, level in zip(REGIMES, (0.0, sigma)):
        received = add_receiver_noise(rf, level)
        for scheme in RECEIVE_SCHEMES:
            if all((layout, regime, scheme, e) in results for e in ESTIMATORS):
                continue
            print(f"{layout}, {regime}: beamforming with '{scheme}'")
            measured, directions, power, voxels, _ = measure_projections(
                received, coords, events, one_by_one, scheme
            )
            for estimator in ESTIMATORS:
                estimate = fit_vectors(measured, directions, power, estimator)
                results[layout, regime, scheme, estimator] = score(*estimate, voxels)
            RESULTS_FILE.write_bytes(pickle.dumps(cache))

print("\nLateral SD (% of peak) along the tube, and detection")
print(f"{'':71s}" + "".join(f"{s:>9s}" for s in SEGMENTS) + "  precision  recall")
for layout in TRANSMIT_LAYOUTS:
    for regime in REGIMES:
        for scheme in RECEIVE_SCHEMES:
            for estimator in ESTIMATORS:
                r = results[layout, regime, scheme, estimator]
                lateral = "".join(f"{r[s]['lateral SD']:8.0f}%" for s in SEGMENTS)
                print(
                    f"{layout:24s}{regime[:8]:9s}{scheme:22s}{estimator:16s}"
                    f"{lateral}{r['precision (%)']:10.0f}%{r['recall (%)']:7.0f}%"
                )


def along_ring(scheme, regime, metric, estimator="power-weighted"):
    """A metric against ring radius: 0 mm is the 5-central-caps control."""
    radii = [0.0, *RING_RADII_MM.values()]
    layouts = ["5 central", *list(TRANSMIT_LAYOUTS)[2:]]
    return radii, [metric(results[lay, regime, scheme, estimator]) for lay in layouts]


# Left: how the error along the tube moves with the ring (fixed petals, power-weighted).
# Middle: every receive scheme and fit, averaged along the tube. Right: detection.
fig, axs = plt.subplots(1, 3, figsize=(16, 5.2), layout="constrained")
segment_colors = dict(zip(SEGMENTS, ("#e0245e", "#f47230", "#257de0")))
for segment in SEGMENTS:
    for regime, ls in zip(REGIMES, (":", "-")):
        radii, values = along_ring(
            "fixed petals", regime, lambda r, s=segment: r[s]["lateral SD"]
        )
        axs[0].plot(
            radii,
            values,
            ls=ls,
            marker="o",
            color=segment_colors[segment],
            label=f"{segment} third" if regime == NOISY else None,
        )
reference = results["4 central", NOISY, "fixed petals", "power-weighted"]
axs[0].axhline(
    np.mean([reference[s]["lateral SD"] for s in SEGMENTS]),
    color="#666666",
    ls="--",
    lw=1,
    label="4 central caps (mean, with noise)",
)
axs[0].set(
    title="Fixed petals, power-weighted (solid: noise, dotted: none)",
    ylabel="lateral SD (% of peak)",
)

scheme_colors = dict(zip(RECEIVE_SCHEMES, ("#191919", "#257de0", "#e0245e")))
for scheme in RECEIVE_SCHEMES:
    for estimator, ls in zip(ESTIMATORS, ("--", "-")):
        radii, values = along_ring(
            scheme,
            NOISY,
            lambda r: np.mean([r[s]["lateral SD"] for s in SEGMENTS]),
            estimator,
        )
        axs[1].plot(
            radii,
            values,
            ls=ls,
            marker="o",
            color=scheme_colors[scheme],
            label=f"{scheme}, {estimator}",
        )
axs[1].set(
    title="Every receive scheme and fit, with noise",
    ylabel="lateral SD, mean along the tube (% of peak)",
    yscale="log",
)

for metric, marker in (("precision (%)", "s"), ("recall (%)", "o")):
    radii, values = along_ring("fixed petals", NOISY, lambda r, m=metric: r[m])
    axs[2].plot(radii, values, marker=marker, color="#191919", label=metric[:-4])
axs[2].set(
    title="Detection with noise (fixed petals, power-weighted)",
    ylabel="%",
    ylim=(0, 105),
)

for ax in axs:
    ax.axvline(BEAM_RADIUS_MM, color="#9aa4b2", lw=1)
    ax.set(xlabel="ring radius (mm); 0 = 5 central caps, grey = cap beam edge")
    ax.grid(color="#e6e6e6")
    ax.legend(frameon=False, fontsize=8)
fig.suptitle(
    f"Spreading the transmits: centre cap + 4 caps on a ring; noise = {NOISY}",
    fontsize=13,
)

if SAVE_FIG:
    fig.savefig(FIG_FOLDER / "receive_and_estimator.png", dpi=150)
else:
    plt.show()
