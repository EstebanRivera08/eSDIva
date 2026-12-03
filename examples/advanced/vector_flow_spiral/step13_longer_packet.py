"""
Step 13: a longer Doppler packet, to test why more receive petals stopped helping.

Step 12 left a hypothesis: past 8 receive directions the random error stays at 18 %
because every projection looks at the same blood scatterers in the same frames, so
their speckle errors are correlated and averaging more angles cannot remove them. A
longer Doppler packet adds new looks in TIME instead: the blood moves on (0.8 mm per
frame at the peak), new scatterers fill each cell, and the Kasai R(1) averages more
lag pairs.

Test: the same 16 caps (Hadamard over 16 emissions), 16 frames instead of 8. The
phantom is deterministic, so frames 1-8 are exactly the step-12 acquisition.

- speckle-limited: 16 frames bring the random error down by about sqrt(2) (18 -> 13 %);
- limited by the angles (the few directions that set the lateral component): no change.

Confound to keep in mind: with N frames the mean-subtraction clutter filter removes
Doppler shifts below about PRF / (2N), so 16 frames also halve the cutoff, which can
move the systematic error (slow projections stop being pulled). The random error is the
discriminating number here.

Second test, on the same RF: 16 frames lowered the systematic error but let more
arrows through outside the vessel. Hypothesis: the lower cutoff now passes the slow
floor leakage around the vessel. Control: 16 frames with the 8-frame cutoff, by
subtracting the mean of each 8-frame half instead of the whole packet. Kasai still
averages R(1) over all 16 frames. If precision comes back, the cutoff was the cause;
if the systematic error stays low, the cutoff was not what lowered it.

    uv run examples/advanced/vector_flow_spiral/step13_longer_packet.py
"""

import pickle

import matplotlib.pyplot as plt
import numpy as np

from step1_spiral_probe import (
    COLORS,
    FIG_FOLDER,
    SAVE_FIG,
    decode,
    hadamard_coded,
    make_simulator,
    titled,
)
from step2_flow_phantom import build_phantom
from step4_vector_flow import (
    CLUTTER_FILTERS,
    add_receiver_noise,
    fit_vectors,
    flow_figures,
    measure_projections,
    save_flow_figures,
    score,
)
from step9_hypothesis_tests import (
    PHANTOM_FOLDER,
    RESULTS_FILE as STEP9_RESULTS,
    centre_ratio,
)
from step11_more_caps_per_frame import CAPS, group_transmits, mean_over, positions
from step12_overlapping_receive import NOISY, RECEIVES, TRANSMITS, petals
from settings import OUT, PACKET, SETTINGS

LONG_PACKET = 2 * PACKET
RESULTS_FILE = OUT / "longer_packet.pkl"
DESIGN_RECEIVES = list(RECEIVES)[:2]  # 4 quadrants, 8 overlapping
FIXED_CUTOFF = f"mean per {PACKET} frames"
# The slow-time mean of each PACKET-frame block subtracted on its own: the same
# high-pass (cutoff about PRF / 2 PACKET) as an 8-frame packet, over any length.
CLUTTER_FILTERS[FIXED_CUTOFF] = lambda iq: (
    iq.reshape(-1, PACKET, *iq.shape[1:])
    - iq.reshape(-1, PACKET, *iq.shape[1:]).mean(axis=1, keepdims=True)
).reshape(iq.shape)
PACKETS = {  # name: (first frame, frames, clutter filter)
    f"frames 1-{PACKET}": (0, PACKET, "mean"),
    f"frames {PACKET + 1}-{LONG_PACKET}": (PACKET, PACKET, "mean"),
    f"{LONG_PACKET} frames": (0, LONG_PACKET, "mean"),
    f"{LONG_PACKET}, {PACKET}-fr cutoff": (0, LONG_PACKET, FIXED_CUTOFF),
}


def acquire():
    """Checkpointed Hadamard RF of the 16 caps over LONG_PACKET frames, and its events."""
    events = group_transmits([[c] for c in CAPS])
    scatterers, amplitudes = build_phantom(len(events) * LONG_PACKET)
    rf, coords = make_simulator(positions).sequence_rf(
        scatterers,
        amplitudes,
        hadamard_coded(events) * LONG_PACKET,
        out_path=PHANTOM_FOLDER / f"RF_16_caps_Hadamard_{LONG_PACKET}_frames",
    )
    return rf, coords, events


if __name__ == "__main__":
    stamp = {**SETTINGS, "receives": DESIGN_RECEIVES, "packets": PACKETS}
    cache = pickle.loads(RESULTS_FILE.read_bytes()) if RESULTS_FILE.exists() else {}
    if cache.get("settings") != stamp:
        cache = {"settings": stamp, "results": {}}
    results = cache["results"]
    sigma = pickle.loads(STEP9_RESULTS.read_bytes())["sigma"]
    rf, coords, events = acquire()
    n = len(events)
    received = decode(add_receiver_noise(rf, sigma), n)

    estimates = {}
    for packet, (first, frames, clutter_filter) in PACKETS.items():
        part = slice(first * n, (first + frames) * n)
        packet_coords = {**coords, "t0_per_event": coords["t0_per_event"][part]}
        for transmit, groups in TRANSMITS.items():
            for receive in DESIGN_RECEIVES:
                key = (transmit, receive, packet)
                print(", ".join(key))
                measured, directions, power, voxels, axes, _ = measure_projections(
                    received[part],
                    packet_coords,
                    events,
                    groups,
                    petals(*RECEIVES[receive]),
                    clutter_filter=clutter_filter,
                    directions="image",
                )
                estimates[key] = fit_vectors(measured, directions, power)
                if key not in results:
                    results[key] = {
                        **score(*estimates[key], voxels),
                        "centre (%)": 100
                        * centre_ratio(estimates[key][0], voxels, "parabolic"),
                    }
                    RESULTS_FILE.write_bytes(pickle.dumps(cache))

    print(f"\n{'':22s}{'':40s}{'packet':22s}lat SD  bias centre  prec recall")
    for (transmit, receive, packet), r in results.items():
        print(
            f"{transmit:22s}{receive:40s}{packet:22s}"
            f"{mean_over(r, 'lateral SD'):5.0f}%{mean_over(r, 'bias'):5.0f}%"
            f"{r['centre (%)']:6.0f}%{r['precision (%)']:6.0f}%{r['recall (%)']:6.0f}%"
        )

    # Figure: random error, systematic error and precision against packet length, one
    # line per design, with the 1/sqrt(N) line a speckle-limited estimate would follow.
    fig, axs = plt.subplots(1, 3, figsize=(20, 6), layout="constrained")
    palette = (COLORS["ink"], COLORS["blue"], COLORS["orange"], COLORS["violet"])
    short, second, long, fixed = PACKETS

    def value(r, metric):
        return r[metric] if metric in r else mean_over(r, metric)

    for color, (transmit, receive) in zip(
        palette, [(t, r) for t in TRANSMITS for r in DESIGN_RECEIVES]
    ):
        label = f"{transmit}; {receive.split(': ')[1]}"
        r = {p: results[transmit, receive, p] for p in PACKETS}
        for ax, metric in zip(axs, ("lateral SD", "bias", "precision (%)")):
            values = [value(r[p], metric) for p in (short, long)]
            ax.plot([PACKET, LONG_PACKET], values, "o-", color=color, ms=9, label=label)
            ax.plot(PACKET, value(r[second], metric), "x", color=color, ms=9)
            ax.plot(
                LONG_PACKET,
                value(r[fixed], metric),
                "s",
                mfc="none",
                color=color,
                ms=11,
            )
        start = mean_over(r[short], "lateral SD")
        axs[0].plot(
            [PACKET, LONG_PACKET],
            [start, start / np.sqrt(2)],
            ls="--",
            lw=1,
            color=color,
            alpha=0.5,
        )
    for ax in axs:
        ax.set(xticks=[PACKET, LONG_PACKET], xlabel="Doppler packet (frames)")
    axs[0].set(ylabel="random error: lateral SD (% of peak)")
    axs[1].set(ylabel="systematic error (%)")
    axs[2].set(ylabel="precision: shown arrows on flow (%)")
    titled(
        axs[0],
        "A   Random error",
        f"Dashed: 1/sqrt(N), the speckle-limited prediction. x: frames "
        f"{PACKET + 1}-{LONG_PACKET}\nalone (a second {PACKET}-frame packet). With noise.",
    )
    titled(
        axs[1],
        "B   Systematic error",
        "Bias of the mean vector, vessel core. A longer packet also\n"
        "halves the clutter-filter cutoff (about PRF / 2N).",
    )
    titled(
        axs[2],
        "C   Precision",
        f"Open squares: {LONG_PACKET} frames with the {PACKET}-frame cutoff (mean of\n"
        f"each {PACKET}-frame half removed): is the cutoff what lets arrows out?",
    )
    axs[0].legend(fontsize=9)
    fig.suptitle(
        "Longer Doppler packet: 16 caps per frame (Hadamard), image directions",
        x=0.01,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    if SAVE_FIG:
        fig.savefig(FIG_FOLDER / "longer_packet.png", dpi=150)

    best = min(
        (k for k in results if k[2] == fixed),
        key=lambda k: mean_over(results[k], "lateral SD")
        + mean_over(results[k], "bias"),
    )
    print(f"\nLowest total error, {fixed}: {best[0]}, {best[1]}")
    save_flow_figures(
        *flow_figures(
            *estimates[best], voxels, axes, f"{best[0]}, {best[1]}, {fixed}\n{NOISY}"
        ),
        "_longer_packet_best",
    )
