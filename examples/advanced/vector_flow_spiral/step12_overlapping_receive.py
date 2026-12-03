"""
Step 12: overlapping receive sub-apertures, to get projections back after summing caps.

Summing transmit caps lowers the floor but leaves few projections (step 10, 11). The
projections can also come from receive: more petals around the probe, each looking
from its own angle. Two ways, on the 16-cap RF of step 11 (processing only):

- overlapping petals: 8 sectors of 90 degrees every 45 degrees (each shares half its
  caps with each neighbour), or 16 every 22.5 degrees. Each petal keeps the size, so
  its resolution and floor, of the 4 quadrants;
- control, disjoint petals: 8 sectors of 45 degrees. More angles, but each petal has
  half the caps (coarser cell, higher floor).

Prediction (a hypothesis until measured): petals that share caps share their speckle
and noise, so their projection errors are correlated and the random error falls less
than 1/sqrt(number of projections). The disjoint control separates "more angles" from
"shared caps".

    uv run examples/advanced/vector_flow_spiral/step12_overlapping_receive.py
"""

import pickle

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Wedge

from step1_spiral_probe import (
    APERTURE_RADIUS_MM,
    COLORS,
    FIG_FOLDER,
    SAVE_FIG,
    decode,
    spiral_positions,
    titled,
)
from step4_vector_flow import (
    BLOOD_SNR_DB,
    WIDE_FNUM,
    add_receiver_noise,
    fit_vectors,
    flow_figures,
    measure_projections,
    save_flow_figures,
    score,
)
from step9_hypothesis_tests import RESULTS_FILE as STEP9_RESULTS, centre_ratio
from step11_more_caps_per_frame import GROUPINGS, acquire, mean_over
from settings import OUT, SETTINGS

NOISY = f"blood {BLOOD_SNR_DB:.0f} dB above receiver noise"
REGIMES = ("no noise", NOISY)
RESULTS_FILE = OUT / "overlapping_receive.pkl"

positions = spiral_positions()
radius = np.hypot(positions[:, 0], positions[:, 1])
azimuth = np.degrees(np.arctan2(positions[:, 1], positions[:, 0]))
OUTER = radius > APERTURE_RADIUS_MM / 2
RECEIVES = {  # (number of sectors, width in degrees)
    "5 petals: centre + 4 quadrants": (4, 90),
    "9 petals: centre + 8 overlapping 90 deg": (8, 90),
    "17 petals: centre + 16 overlapping 90 deg": (16, 90),
    "9 petals: centre + 8 disjoint 45 deg (control)": (8, 45),
}
TRANSMITS = {
    "16 caps, all summed": GROUPINGS["16 caps, all summed (5)"],
    "16 caps, in fours": GROUPINGS["16 caps, summed in fours (20)"],
}


def petals(sectors, width_deg):
    """Receive apertures: the centre disc, then `sectors` outer sectors of `width_deg`
    centred every 360/sectors degrees (overlapping when width > 360/sectors)."""
    masks = [~OUTER]
    for centre in np.arange(sectors) * 360 / sectors:
        offset = (azimuth - centre + 180) % 360 - 180
        masks.append(OUTER & (np.abs(offset) < width_deg / 2))
    return [(mask, WIDE_FNUM) for mask in masks]


if __name__ == "__main__":
    stamp = {**SETTINGS, "receives": RECEIVES, "transmits": TRANSMITS}
    cache = pickle.loads(RESULTS_FILE.read_bytes()) if RESULTS_FILE.exists() else {}
    if cache.get("settings") != stamp:
        cache = {"settings": stamp, "results": {}}
    results = cache["results"]
    sigma = pickle.loads(STEP9_RESULTS.read_bytes())["sigma"]
    rf, coords, events = acquire()

    estimates = {}
    for regime, level in zip(REGIMES, (0.0, sigma)):
        received = decode(add_receiver_noise(rf, level), len(events))
        for transmit, groups in TRANSMITS.items():
            for receive, shape in RECEIVES.items():
                key = (transmit, receive, regime)
                print(", ".join(key))
                measured, directions, power, voxels, axes, _ = measure_projections(
                    received,
                    coords,
                    events,
                    groups,
                    petals(*shape),
                    directions="image",
                )
                estimates[key] = fit_vectors(measured, directions, power)
                if key not in results:
                    results[key] = {
                        **score(*estimates[key], voxels),
                        "centre (%)": 100
                        * centre_ratio(estimates[key][0], voxels, "parabolic"),
                        "projections": measured.shape[-1],
                    }
                    RESULTS_FILE.write_bytes(pickle.dumps(cache))

    print(f"\n{'':22s}{'':48s}{'regime':10s}  K  lat SD  bias centre  prec recall")
    for key, r in results.items():
        transmit, receive, regime = key
        print(
            f"{transmit:22s}{receive:48s}{regime[:9]:10s}{r['projections']:3d}"
            f"{mean_over(r, 'lateral SD'):6.0f}%{mean_over(r, 'bias'):5.0f}%"
            f"{r['centre (%)']:6.0f}%{r['precision (%)']:6.0f}%{r['recall (%)']:6.0f}%"
        )

    # Figure: the petals, then random error against the number of projections (with
    # the 1/sqrt(K) line independent projections would follow), bias, detection.
    fig, axs = plt.subplots(1, 4, figsize=(22, 6.2), layout="constrained")
    layout = axs[0]
    layout.grid(False)
    layout.scatter(*positions[:, :2].T, s=10, color=COLORS["faint"])
    for k, centre in enumerate(np.arange(8) * 45):
        layout.add_patch(
            Wedge(
                (0, 0),
                APERTURE_RADIUS_MM,
                centre - 45,
                centre + 45,
                width=APERTURE_RADIUS_MM / 2,
                alpha=0.12,
                color=plt.get_cmap("tab10")(k),
            )
        )
    layout.add_patch(
        plt.Circle((0, 0), APERTURE_RADIUS_MM / 2, fill=False, color=COLORS["ink"])
    )
    edge = 1.05 * APERTURE_RADIUS_MM
    layout.set(
        aspect="equal",
        xlabel="x on the probe (mm)",
        ylabel="y on the probe (mm)",
        xlim=(-edge, edge),
        ylim=(-edge, edge),
    )
    titled(
        layout,
        "A   8 overlapping receive petals",
        "Centre disc + 8 sectors of 90 deg every 45 deg (shaded):\n"
        "each sector shares half its caps with each neighbour.",
    )
    receive_colors = dict(
        zip(
            RECEIVES,
            (COLORS["ink"], COLORS["blue"], COLORS["violet"], COLORS["orange"]),
        )
    )
    transmit_markers = dict(zip(TRANSMITS, ("o", "s")))
    for (transmit, receive, regime), r in results.items():
        if regime != NOISY:
            continue
        style = {
            "color": receive_colors[receive],
            "marker": transmit_markers[transmit],
            "ms": 10,
            "ls": "",
        }
        axs[1].plot(r["projections"], mean_over(r, "lateral SD"), **style)
        axs[2].plot(r["projections"], mean_over(r, "bias"), **style)
        axs[3].plot(r["recall (%)"], r["precision (%)"], **style)
    for transmit in TRANSMITS:
        base = results[transmit, list(RECEIVES)[0], NOISY]
        k = np.geomspace(base["projections"], 4 * 17, 50)
        axs[1].plot(
            k,
            mean_over(base, "lateral SD") * np.sqrt(base["projections"] / k),
            color=COLORS["faint"],
            ls="--",
            lw=1,
        )
    axs[1].set(
        xscale="log",
        xlabel="projections per voxel",
        ylabel="random error: lateral SD (% of peak)",
    )
    titled(
        axs[1],
        "B   Do more petals help?",
        "Dashed: 1/sqrt(K) from 4 quadrants, what independent\n"
        "projections would give. With noise.",
    )
    axs[2].set(
        xscale="log", xlabel="projections per voxel", ylabel="systematic error (%)"
    )
    titled(axs[2], "C   Systematic error", "Bias of the mean vector, vessel core.")
    axs[3].set(
        xlabel="recall: share of the vessel shown (%)",
        ylabel="precision: shown arrows on flow (%)",
        xlim=(85, 100),
        ylim=(60, 90),
    )
    titled(axs[3], "D   Detection (zoomed)", "Top-right is best. With noise.")
    handles = [
        plt.Line2D([], [], color=c, marker="o", ls="", ms=9, label=n)
        for n, c in receive_colors.items()
    ] + [
        plt.Line2D([], [], color=COLORS["muted"], marker=m, ls="", ms=9, label=n)
        for n, m in transmit_markers.items()
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, fontsize=9)
    fig.suptitle(
        "Overlapping receive petals: 16 caps per frame (Hadamard), image directions",
        x=0.01,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    if SAVE_FIG:
        fig.savefig(FIG_FOLDER / "overlapping_receive.png", dpi=150)

    best = min(
        (k for k in results if k[2] == NOISY),
        key=lambda k: mean_over(results[k], "lateral SD")
        + mean_over(results[k], "bias"),
    )
    print(f"\nLowest total error with noise: {best[0]}, {best[1]}")
    save_flow_figures(
        *flow_figures(*estimates[best], voxels, axes, f"{best[0]}, {best[1]}\n{NOISY}"),
        "_overlapping_best",
    )
