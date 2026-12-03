"""
Step 11: more caps per frame, to lower the floor without losing projections.

Step 10 showed a trade-off: summing transmit caps lowers the sparse array's floor (fewer
false arrows, less systematic error), but each sum removes projections (more random
error). More caps per frame could give both.

Firing several caps AT ONCE as one source does not work on this probe, and the first
check here shows why: neighbouring caps are 3.6 wavelengths apart, so a group fired
together is a sparse transmitter whose wavefronts come from different centres. Delays
can line them up along one direction only; elsewhere they arrive more than a
wavelength apart (fringes, a wrong transmit time). Test: a point at 50 mm imaged with
a delayed pair lands 2 mm too deep, with a delayed four more than 5 mm off; a single
cap lands at 50.05 mm. So every cap must be decoded on its own (Hadamard), and more
caps per frame means more emissions per frame:

- 16 caps (8 on the 1/2-cone ring, 8 on the 3/4 ring), Hadamard over 16 emissions:
  twice the caps, but a frame twice as long, so the Doppler PRF and with it the
  Nyquist velocity c PRF / (4 f) halve, and so does the clutter-filter cutoff.
  Prediction: some of the fastest projections wrap (aliasing), while slow ones clear
  the cutoff.
- Its 16 cap images then grouped in processing, as in step 10: one by one (80
  projections), in pairs (40), in fours (20), all summed (5).

Every design: fixed receive petals, Kasai, directions measured in each image (step 9),
power-weighted fit, with and without receiver noise (the step-9 amplifier).

    uv run examples/advanced/vector_flow_spiral/step11_more_caps_per_frame.py
"""

import pickle
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import hilbert

from step1_spiral_probe import (
    COLORS,
    C,
    FIG_FOLDER,
    SAVE_FIG,
    VIRTUAL_SOURCE_DEPTH_MM,
    beamform,
    decode,
    hadamard_coded,
    listening_probe,
    make_simulator,
    spiral_positions,
    titled,
)
from step2_flow_phantom import PRF_EMISSION, build_phantom, true_velocity
from step4_vector_flow import (
    BLOOD_SNR_DB,
    SEGMENTS,
    add_receiver_noise,
    doppler_iq,
    fit_vectors,
    flow_figures,
    measure_projections,
    save_flow_figures,
    score,
    vessel_core,
)
from step5_design_the_transmit import BEAM_RADIUS_MM, caps_on_ring
from step9_hypothesis_tests import (
    PHANTOM_FOLDER,
    RESULTS_FILE as STEP9_RESULTS,
    centre_ratio,
)
from step10_strategies import RESULTS_FILE as STEP10_RESULTS
from settings import OUT, PACKET, SETTINGS

NOISY = f"blood {BLOOD_SNR_DB:.0f} dB above receiver noise"
REGIMES = ("no noise", NOISY)
RESULTS_FILE = OUT / "more_caps_per_frame.pkl"
GROUP_SOURCE_BEHIND_MM = abs(VIRTUAL_SOURCE_DEPTH_MM)  # extra depth of a group source

positions = spiral_positions()
probe = listening_probe(positions)
HALF = caps_on_ring(8, BEAM_RADIUS_MM / 2)
THREE_QUARTER = caps_on_ring(8, 0.75 * BEAM_RADIUS_MM, rotation_deg=22.5)
HALF_16 = caps_on_ring(16, BEAM_RADIUS_MM / 2)
THREE_QUARTER_16 = caps_on_ring(16, 0.75 * BEAM_RADIUS_MM, rotation_deg=11.25)


def group_transmits(groups):
    """One event per group of caps, delayed to diverge from one point behind the group.

    Each cap radiates from its own virtual source VS_i a few mm behind it. Placing the
    group source V behind their centroid and delaying cap i by |VS_i - V| / c makes the
    waves leave as if from V (exactly along each line V -> VS_i, approximately
    elsewhere), so the group beamforms as one source and adds its caps' energy. A
    single cap keeps its own source and no delay.
    """
    events = []
    for group in groups:
        sources = positions[group] + [0, 0, VIRTUAL_SOURCE_DEPTH_MM]
        source = sources[0]
        delays = np.zeros(len(positions), np.float32)
        if len(group) > 1:
            source = sources.mean(axis=0) - [0, 0, GROUP_SOURCE_BEHIND_MM]
            delays[group] = np.linalg.norm(sources - source, axis=-1) / C
        apodization = np.zeros(len(positions), np.float32)
        apodization[group] = 1.0
        events.append(
            {"delays": delays, "apodization": apodization, "virtual_source_mm": source}
        )
    return events


CAPS = np.concatenate([HALF, THREE_QUARTER])
FOLDER = "RF_16_caps_Hadamard"
# Neighbours: cap k of the 1/2 ring with cap k of the 3/4 ring (22.5 deg apart).
GROUPINGS = {
    "16 caps, one by one (80 projections)": [[k] for k in range(16)],
    "16 caps, summed in pairs (40)": [[k, 8 + k] for k in range(8)],
    "16 caps, summed in fours (20)": [
        [2 * j, 2 * j + 1, 8 + 2 * j, 9 + 2 * j] for j in range(4)
    ],
    "16 caps, all summed (5)": [list(range(16))],
}
TRIED_TOGETHER = {  # caps fired at once as one delayed source: the refuted path
    "pair": [[HALF[0], THREE_QUARTER[0]]],
    "four": [[HALF_16[0], HALF_16[1], THREE_QUARTER_16[0], THREE_QUARTER_16[1]]],
}


def acquire(coded=True):
    """Checkpointed RF of the 16 caps (Hadamard-coded, or one cap per emission) and
    their events, one per cap."""
    events = group_transmits([[c] for c in CAPS])
    scatterers, amplitudes = build_phantom(len(events) * PACKET)
    rf, coords = make_simulator(positions).sequence_rf(
        scatterers,
        amplitudes,
        (hadamard_coded(events) if coded else events) * PACKET,
        out_path=PHANTOM_FOLDER / (FOLDER if coded else "RF_16_caps"),
    )
    return rf, coords, events


def focus_check(groups, profile=False):
    """Depth (mm) where a point at 50 mm images with the first group fired as one
    source, or with `profile` its depth axis and envelope along the beam axis."""
    events = group_transmits(groups[:1])
    point = np.array([[0.0, 0.0, 50.0]], np.float32)
    rf, coords = make_simulator(positions).sequence_rf(point, [1.0], events)
    grid = {
        "x_extent": [-1, 1],
        "y_extent": [-1, 1],
        "z_extent": [40, 60],
        "dx": 1.0,
        "dy": 1.0,
        "dz": 0.05,
    }
    volume, axes = beamform(rf, coords, events, probe, grid)
    envelope = np.abs(hilbert(volume, axis=-1)).max(axis=(0, 1))
    if profile:
        return axes["z_mm"], envelope
    return axes["z_mm"][envelope.argmax()]


def mean_over(r, key):
    return np.mean([r[s][key] for s in SEGMENTS])


if __name__ == "__main__":
    assert len(set(CAPS)) == len(CAPS), "a cap is fired twice"
    print(f"single cap: a point at 50 mm images at {focus_check([[CAPS[0]]]):.2f} mm")
    for name, groups in TRIED_TOGETHER.items():
        print(f"delayed {name} fired together: images at {focus_check(groups):.2f} mm")

    stamp = {**SETTINGS, "caps": CAPS.tolist(), "groupings": GROUPINGS}
    cache = pickle.loads(RESULTS_FILE.read_bytes()) if RESULTS_FILE.exists() else {}
    if cache.get("settings") != stamp:
        cache = {"settings": stamp, "results": {}}
    results = cache["results"]
    sigma = pickle.loads(STEP9_RESULTS.read_bytes())["sigma"]

    rf, coords, events = acquire()
    prf = PRF_EMISSION / len(events)
    estimates = {}
    for regime, level in zip(REGIMES, (0.0, sigma)):
        received = decode(add_receiver_noise(rf, level), len(events))
        _, echo_frequency, *_ = doppler_iq(received, coords, events, [0])
        nyquist = C * prf / (4 * echo_frequency)
        for name, groups in GROUPINGS.items():
            print(f"{name}, {regime}")
            measured, directions, power, voxels, axes, _ = measure_projections(
                received, coords, events, groups, "fixed petals", directions="image"
            )
            estimates[name, regime] = fit_vectors(measured, directions, power)
            core = vessel_core(voxels)
            expected = np.abs(
                np.sum(directions[core] * true_velocity(voxels[core])[:, None], -1)
            )
            results[name, regime] = {
                **score(*estimates[name, regime], voxels),
                "centre (%)": 100
                * centre_ratio(estimates[name, regime][0], voxels, "parabolic"),
                "Nyquist (m/s)": nyquist,
                "aliased (%)": 100 * np.mean(expected > nyquist),
            }
            RESULTS_FILE.write_bytes(pickle.dumps(cache))
    print(
        f"Nyquist velocity {nyquist:.2f} m/s (echo at {echo_frequency / 1e6:.2f} MHz)"
    )

    # Control: is the extra systematic error the Hadamard decoding? Decoding assumes the
    # blood stands still over the 16 coded emissions (1.6 ms, 0.8 mm at 0.5 m/s, about
    # half a wavelength). The same caps fired one per emission have no decoding step.
    plain_rf, plain_coords, _ = acquire(coded=False)
    for name in ("16 caps, one by one (80 projections)", "16 caps, all summed (5)"):
        measured, directions, power, *_ = measure_projections(
            plain_rf,
            plain_coords,
            events,
            GROUPINGS[name],
            "fixed petals",
            directions="image",
        )
        estimate = fit_vectors(measured, directions, power)
        uncoded = score(*estimate, voxels)
        coded = results[name, "no noise"]
        print(
            f"control, no noise, {name}: systematic error "
            f"{mean_over(coded, 'bias'):.0f} % coded -> "
            f"{mean_over(uncoded, 'bias'):.0f} % uncoded; centre "
            f"{coded['centre (%)']:.0f} -> "
            f"{100 * centre_ratio(estimate[0], voxels, 'parabolic'):.0f} %"
        )

    # Step-10 references: the same 8 caps, one per emission, grouped in processing.
    step10 = pickle.loads(STEP10_RESULTS.read_bytes())["results"]
    references = {
        "8 caps, one per emission (step 10)": "Doppler, 40 projections, "
        "image directions",
        "8 caps, summed in pairs after (step 10)": "Doppler, caps summed in pairs, "
        "image directions",
        "8 caps, all summed after (step 10)": "Doppler, 8 caps summed, "
        "image directions",
    }
    rows = {
        **{k: (step10, v) for k, v in references.items()},
        **{k: (results, k) for k in GROUPINGS},
    }

    print(f"\n{'':46s}{'regime':10s} lat SD  bias  centre  prec  recall  aliased")
    for label, (table, key) in rows.items():
        for regime in REGIMES:
            r = table[key, regime]
            aliased = f"{r['aliased (%)']:8.0f}%" if "aliased (%)" in r else ""
            print(
                f"{label:46s}{regime[:9]:10s}{mean_over(r, 'lateral SD'):5.0f}%"
                f"{mean_over(r, 'bias'):5.0f}%{r['centre (%)']:7.0f}%"
                f"{r['precision (%)']:6.0f}%{r['recall (%)']:7.0f}%{aliased}"
            )

    # Figure: where the groups fire, then the errors and the detection of every design.
    fig, axs = plt.subplots(1, 4, figsize=(22, 5.8), layout="constrained")
    layout, profile = axs[:2]
    layout.grid(False)
    layout.scatter(*positions[:, :2].T, s=10, color=COLORS["grid"])
    for ring, color, label in (
        (HALF, COLORS["blue"], "1/2-cone ring (8)"),
        (THREE_QUARTER, COLORS["orange"], "3/4-cone ring (8)"),
    ):
        layout.scatter(
            *positions[ring, :2].T, s=55, color=color, edgecolor="white", label=label
        )
    layout.set(
        aspect="equal",
        xlabel="x on the probe (mm)",
        ylabel="y on the probe (mm)",
        xlim=(-45, 45),
        ylim=(-45, 45),
    )
    layout.legend(loc="upper right", fontsize=8)
    titled(
        layout,
        "A   The 16 caps",
        "Probe from above; grey: all 252 caps. Each cap fired\n"
        "on its own (Hadamard over 16 emissions per frame).",
    )
    depths = {"single cap": focus_check([[CAPS[0]]], profile=True)}
    for name, groups in TRIED_TOGETHER.items():
        depths[f"delayed {name}, fired together"] = focus_check(groups, profile=True)
    for (name, (z, envelope)), color in zip(
        depths.items(), (COLORS["ink"], COLORS["blue"], COLORS["orange"])
    ):
        if envelope.max() == 0:  # the delays put no echo inside the window at all
            name += " (no image within 40-60 mm)"
        profile.plot(z, envelope / max(envelope.max(), 1e-30), color=color, label=name)
    profile.axvline(50, color=COLORS["faint"], ls=":", lw=1)
    profile.set(xlabel="depth (mm)", ylabel="image of the point (normalized)")
    profile.legend(loc="upper left", fontsize=8)
    titled(
        profile,
        "B   Why not fire caps together?",
        "A point at 50 mm (dotted). Caps 3.6 wavelengths apart cannot\n"
        "form one wavefront: the group misplaces and smears it.",
    )
    colors = (
        COLORS["faint"],
        COLORS["muted"],
        COLORS["ink"],
        COLORS["blue"],
        COLORS["violet"],
        COLORS["orange"],
        COLORS["red"],
    )
    for i, ((label, (table, key)), color) in enumerate(zip(rows.items(), colors)):
        for regime, filled in zip(REGIMES, (False, True)):
            r = table[key, regime]
            style = {
                "color": color,
                "ms": 10,
                "mew": 1.8,
                "mfc": color if filled else COLORS["surface"],
            }
            axs[2].plot(mean_over(r, "lateral SD"), i, "o", **style)
            axs[2].plot(mean_over(r, "bias"), i, "s", **style)
            axs[3].plot(
                r["recall (%)"],
                r["precision (%)"],
                "o",
                label=label if filled else None,
                **style,
            )
    axs[2].set_yticks(range(len(rows)), [k.replace(", ", ",\n", 1) for k in rows])
    axs[2].invert_yaxis()
    axs[2].set(xlabel="% of the 0.5 m/s peak speed")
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
    axs[3].legend(loc="lower left", fontsize=8)
    titled(axs[3], "D   Detection", "Filled: with noise; hollow: without.")
    fig.suptitle(
        "More caps per frame: 16 caps decoded one by one, grouped afterwards",
        x=0.01,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    if SAVE_FIG:
        fig.savefig(FIG_FOLDER / "more_caps_per_frame.png", dpi=150)

    best = min(
        GROUPINGS,
        key=lambda n: mean_over(results[n, NOISY], "lateral SD")
        + mean_over(results[n, NOISY], "bias"),
    )
    print(f"\nLowest total error with noise: {best}")
    save_flow_figures(
        *flow_figures(*estimates[best, NOISY], voxels, axes, f"{best}\n{NOISY}"),
        "_more_caps_best",
    )
