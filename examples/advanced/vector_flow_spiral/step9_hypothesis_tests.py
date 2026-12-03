"""
Step 9: why arrows outside the vessel, and why a flattened profile? Tests, not guesses.

Every test runs on the lowest-error design of step 8 (8 caps on the 1/2 + 3/4 cone
rings, Hadamard-coded, fixed receive petals, power-weighted fit). Each hypothesis comes
with the run that could prove it wrong:

- H1, the false arrows are blood echo put in the wrong place, not receiver noise.
  Test: the same RF with and without noise. If noise made them, the run without noise
  has none.
- H2, the misplaced echo is the sparse spiral's diffuse floor, summed over the whole
  moving vessel, rather than the main lobe blurring the wall. Test: image a margin that
  holds no scatterer at all and plot the flow power against the distance from the
  vessel. A main lobe falls off within about one resolution cell (1-3 mm here); a floor
  stays flat far away. A floor made by the receive caps also drops when more transmit
  caps, spread over the probe, are summed coherently (two-way floor ~ 1 / (N_tx N_rx)).
- H3, the flattened profile (centre at about 60 % of the true peak) is blur over the
  resolution cell, not a scale error of the estimator or of the projection directions.
  Test: the same scatterers with plug flow (every blood scatterer at the peak speed).
  Blur cannot lower the middle of a plug wider than the cell; a scale error lowers it
  as much as the parabola's.
- H4, the scale error is the projection direction: the geometry (a_tx + a_rx)/2 is not
  the direction the beamformed image actually reads along, because the caps'
  directivity, the pulse spectrum and the beamformer reshape the image's local
  spatial frequency. Test: measure that spatial frequency in each projection's image
  and compare each projection's reading with the speed both directions predict.

    uv run examples/advanced/vector_flow_spiral/step9_hypothesis_tests.py
"""

import pickle

import matplotlib.pyplot as plt
import numpy as np

from step1_spiral_probe import (
    COLORS,
    FIG_FOLDER,
    SAVE_FIG,
    decode,
    diverging_transmits,
    hadamard_coded,
    make_simulator,
    spiral_positions,
    titled,
)
from step2_flow_phantom import (
    TISSUE_BOX_MM,
    VESSEL_CENTER_MM,
    VESSEL_LENGTH_MM,
    VESSEL_RADIUS_MM,
    along_and_across,
    build_phantom,
    true_velocity,
)
from step4_vector_flow import (
    BLOOD_SNR_DB,
    GRID_MM,
    POOL_MM,
    add_receiver_noise,
    doppler_iq,
    fit_vectors,
    flow_figures,
    kept_blocks,
    measure_projections,
    receive_groups,
    receiver_noise_sigma,
    score,
    trust,
    vessel_frame,
)
from step5_design_the_transmit import BEAM_RADIUS_MM, caps_on_ring
from esdiva.io import RFDataset
from settings import OUT, PACKET, PHANTOM_SEEDS, SETTINGS

NOISY = f"blood {BLOOD_SNR_DB:.0f} dB above receiver noise"
RESULTS_FILE = OUT / "hypothesis_tests.pkl"
PHANTOM_FOLDER = OUT / f"phantom_{PHANTOM_SEEDS[0]}"
MARGIN_MM = 12.0  # empty margin imaged around the phantom box: no scatterer lives there

positions = spiral_positions()
CAPS = np.concatenate(
    [
        caps_on_ring(4, BEAM_RADIUS_MM / 2),
        caps_on_ring(4, 0.75 * BEAM_RADIUS_MM, rotation_deg=45),
    ]
)
events = diverging_transmits(positions, CAPS)
ONE_BY_ONE = [[i] for i in range(len(events))]


def acquire(folder, profile="parabolic"):
    """Checkpointed, Hadamard-coded RF of the design; step 8 already holds the parabolic one."""
    scatterers, amplitudes = build_phantom(len(events) * PACKET, profile=profile)
    return make_simulator(positions).sequence_rf(
        scatterers,
        amplitudes,
        hadamard_coded(events) * PACKET,
        out_path=PHANTOM_FOLDER / folder,
    )


def distance_from_vessel(points):
    """Distance (mm) to the tube surface, negative inside: across the wall, or past an end."""
    along, across = along_and_across(points)
    radial = across - VESSEL_RADIUS_MM
    past_end = np.abs(along) - VESSEL_LENGTH_MM / 2
    outside = np.hypot(np.maximum(radial, 0), np.maximum(past_end, 0))
    return np.where(
        (radial < 0) & (past_end < 0), np.maximum(radial, past_end), outside
    )


def profile_across(velocity, voxels, bins):
    """Mean speed along the vessel vs distance from its axis, over the central 30 mm."""
    u, *_ = vessel_frame()
    along, across = along_and_across(voxels)
    middle = np.abs(along) < 15
    speed = velocity[middle] @ u
    index = np.digitize(across[middle], bins)
    return np.array([np.nanmean(speed[index == k]) for k in range(1, len(bins))])


def centre_ratio(velocity, voxels, profile):
    """Measured / true speed along the vessel within 1.5 mm of the axis (central 30 mm)."""
    u, *_ = vessel_frame()
    along, across = along_and_across(voxels)
    centre = (np.abs(along) < 15) & (across < 1.5)
    return np.mean(velocity[centre] @ u) / np.mean(
        true_velocity(voxels[centre], profile) @ u
    )


if __name__ == "__main__":
    stamp = {**SETTINGS, "caps": CAPS.tolist(), "margin": MARGIN_MM}
    cache = pickle.loads(RESULTS_FILE.read_bytes()) if RESULTS_FILE.exists() else {}
    if cache.get("settings") != stamp:
        cache = {"settings": stamp}

    rf, coords = acquire("RF_8_at_two_rings_Hadamard")
    if "sigma" not in cache:  # the step-8 amplifier: set on the 4-central-caps RF
        rf4, coords4 = RFDataset(PHANTOM_FOLDER / "RF_4_central").load_all()
        cache["sigma"] = receiver_noise_sigma(
            rf4, coords4, diverging_transmits(positions)
        )

    # H1: the same estimate with and without receiver noise.
    estimates = {}
    for regime, level in (("no noise", 0.0), (NOISY, cache["sigma"])):
        received = decode(add_receiver_noise(rf, level), len(events))
        measured, directions, power, voxels, axes, _ = measure_projections(
            received, coords, events, ONE_BY_ONE, "fixed petals"
        )
        estimates[regime] = fit_vectors(measured, directions, power)
    block = tuple(int(round(POOL_MM / GRID_MM[k])) for k in ("dx", "dy", "dz"))
    false_arrows = {}
    for regime, (velocity, flow_power, residual) in estimates.items():
        result = score(velocity, flow_power, residual, voxels)
        centres, _, kept = kept_blocks(
            voxels, velocity, trust(flow_power, residual), block
        )
        distance = distance_from_vessel(centres)
        false_arrows[regime] = distance[kept & (distance > 0)]
        print(
            f"H1 {regime:34s} precision {result['precision (%)']:3.0f} %  recall "
            f"{result['recall (%)']:3.0f} %  false arrows {len(false_arrows[regime])}, "
            f"median {np.median(false_arrows[regime]):.1f} mm from the wall"
        )

    # H2: flow power around the vessel, out into an empty margin, for four images.
    wide_grid = {
        **GRID_MM,
        **{
            f"{k}_extent": [
                TISSUE_BOX_MM[k][0] - MARGIN_MM,
                TISSUE_BOX_MM[k][1] + MARGIN_MM,
            ]
            for k in "xyz"
        },
    }
    petal = receive_groups(positions)["centre"]
    IMAGES = {
        "1 cap, centre petal": ([0], petal),
        "1 cap, all 252 caps": ([0], None),
        "8 caps summed, centre petal": (range(len(events)), petal),
        "8 caps summed, all 252 caps": (range(len(events)), None),
    }
    DISTANCE_BINS = np.arange(-4, MARGIN_MM + 3.01, 0.5)
    if "spill" not in cache:
        received = decode(rf, len(events))
        cache["spill"] = {}
        for name, (group, listening) in IMAGES.items():
            print(f"H2 beamforming '{name}' on the wide grid")
            iq, _, wide_voxels, _ = doppler_iq(
                received, coords, events, group, listening, grid_mm=wide_grid
            )
            power = (np.abs(iq) ** 2).mean(axis=0)
            distance = distance_from_vessel(wide_voxels)
            index = np.digitize(distance, DISTANCE_BINS)
            inside = np.median(power[distance < -1])
            cache["spill"][name] = 10 * np.log10(
                [
                    np.median(power[index == k]) / inside
                    for k in range(1, len(DISTANCE_BINS))
                ]
            )
        RESULTS_FILE.write_bytes(pickle.dumps(cache))

    # H3: parabolic vs plug flow, same scatterers, no noise.
    PROFILE_BINS = np.arange(0, VESSEL_RADIUS_MM + 4.01, 0.5)
    profiles = {"parabolic": estimates["no noise"][0]}
    plug_rf, plug_coords = acquire("RF_8_at_two_rings_Hadamard_plug", "plug")
    measured, directions, power, *_ = measure_projections(
        decode(plug_rf, len(events)), plug_coords, events, ONE_BY_ONE, "fixed petals"
    )
    profiles["plug"] = fit_vectors(measured, directions, power)[0]
    ratios = {name: centre_ratio(v, voxels, name) for name, v in profiles.items()}
    for name, ratio in ratios.items():
        print(f"H3 {name:9s} centre speed = {100 * ratio:.0f} % of true")

    # H4: each projection, plug flow core, against the speed it should read with the
    # direction from the probe geometry and with the direction measured in its image.
    image_measured, image_directions, image_power, *_ = measure_projections(
        decode(plug_rf, len(events)),
        plug_coords,
        events,
        ONE_BY_ONE,
        "fixed petals",
        directions="image",
    )
    along, across = along_and_across(voxels)
    core = (across < 2) & (np.abs(along) < 15)
    truth = true_velocity(voxels[core], "plug")[:, None, :]
    readings = np.median(measured[core], axis=0)
    expected = {
        name: np.median(np.sum(d[core] * truth, -1), axis=0)
        for name, d in (("geometry", directions), ("image", image_directions))
    }
    image_plug = fit_vectors(image_measured, image_directions, image_power)[0]
    ratios["plug, image directions"] = centre_ratio(image_plug, voxels, "plug")
    for name, value in expected.items():
        print(
            f"H4 directions from {name:8s}: reading / expected = "
            f"{np.median(readings / value):.2f} (median of {len(value)} projections)"
        )
    print(
        f"H4 plug, image directions: centre = {100 * ratios['plug, image directions']:.0f} %"
    )
    RESULTS_FILE.write_bytes(pickle.dumps(cache))

    # Figure 1: the 3-D vectors with and without noise, side by side.
    shots = {}
    for regime, estimate in estimates.items():
        _, render_flow = flow_figures(*estimate, voxels, axes, regime)
        scene = render_flow(False)
        shots[regime] = scene.screenshot(return_img=True)
        scene.close()
    plt.close("all")
    fig3d, axs = plt.subplots(1, 2, figsize=(16, 6.6), layout="constrained")
    for ax, (regime, image) in zip(axs, shots.items()):
        ax.imshow(image[60:])  # crop the scene's own title: the panel title replaces it
        ax.set_axis_off()
        ax.set_title(
            "A   Without receiver noise (speckle only)"
            if regime == "no noise"
            else f"B   With receiver noise ({NOISY})",
            fontsize=13,
        )
    fig3d.suptitle(
        "Same RF, same processing: 8 caps on two rings, Hadamard, fixed receive "
        "petals. Grey tube = true vessel; arrows = 2 mm trust-pooled vectors, "
        "colour = speed",
        x=0.01,
        ha="left",
        fontsize=12,
        color=COLORS["muted"],
    )

    # Figure 2: the three tests.
    fig, axs = plt.subplots(1, 4, figsize=(22, 5.8), layout="constrained")
    for regime, color in (("no noise", COLORS["blue"]), (NOISY, COLORS["orange"])):
        axs[0].hist(
            false_arrows[regime],
            np.arange(0, 13, 1.0),
            color=color,
            alpha=0.75,
            label=f"{'without' if regime == 'no noise' else 'with'} noise: "
            f"{len(false_arrows[regime])} false arrows",
        )
    axs[0].set(
        xlabel="distance of the arrow from the vessel wall (mm)", ylabel="arrows"
    )
    axs[0].legend(loc="upper right")
    titled(
        axs[0],
        "A   H1: where are the false arrows?",
        "Arrows drawn outside the vessel. Present without noise:\n"
        "real blood echo, shown in the wrong place.",
    )

    middles = (DISTANCE_BINS[:-1] + DISTANCE_BINS[1:]) / 2
    for (name, spill), color, ls in zip(
        cache["spill"].items(),
        (COLORS["orange"], COLORS["blue"], COLORS["orange"], COLORS["blue"]),
        ("--", "--", "-", "-"),
    ):
        axs[1].plot(middles, spill, color=color, ls=ls, label=name)
    axs[1].axvspan(middles[0], 0, color=COLORS["grid"], lw=0)
    axs[1].text(-2, -3, "inside", ha="center", color=COLORS["muted"])
    axs[1].axvline(3.0, color=COLORS["faint"], ls=":", lw=1)
    axs[1].text(
        3.3,
        -40,
        "no scatterer at all\nbeyond ~here",
        color=COLORS["muted"],
        fontsize=8.5,
    )
    axs[1].set(
        xlabel="distance from the vessel wall (mm)",
        ylabel="flow power (dB re. inside the vessel)",
        ylim=(-45, 3),
    )
    axs[1].legend(loc="upper right", fontsize=8.5)
    titled(
        axs[1],
        "B   H2: blur near the wall, or a floor far away?",
        "Median blood-echo power after the clutter filter, no noise. Blur:\n"
        "falls within 1-3 mm. Floor: stays flat. Dashed: 1 transmit cap.",
    )

    across = (PROFILE_BINS[:-1] + PROFILE_BINS[1:]) / 2
    u, side, _ = vessel_frame()
    line = VESSEL_CENTER_MM + across[:, None] * side
    for name, color in (("parabolic", COLORS["blue"]), ("plug", COLORS["orange"])):
        axs[2].plot(across, true_velocity(line, name) @ u, color=color, lw=1.2, ls="--")
        axs[2].plot(
            across,
            profile_across(profiles[name], voxels, PROFILE_BINS),
            color=color,
            marker="o",
            ms=4,
            label=f"{name}: centre measured at {100 * ratios[name]:.0f} % of true",
        )
    axs[2].axvspan(0, VESSEL_RADIUS_MM, color=COLORS["grid"], lw=0)
    axs[2].set(
        xlabel="distance from the vessel axis (mm)",
        ylabel="speed along the vessel (m/s)",
        ylim=(-0.05, 0.62),
    )
    axs[2].legend(loc="upper right", fontsize=8.5)
    titled(
        axs[2],
        "C   H3: blur or scale error?",
        "Dashed: true, solid: measured (no noise). Blur cannot lower the\n"
        "middle of a plug; a scale error lowers plug and parabola alike.",
    )

    for (name, value), color in zip(
        expected.items(), (COLORS["blue"], COLORS["orange"])
    ):
        axs[3].plot(
            value, readings, "o", color=color, ms=6, label=f"direction from {name}"
        )
    axs[3].axline((0, 0), slope=1, color=COLORS["ink"], lw=1, ls="--")
    axs[3].text(0.33, 0.36, "reading = expected", rotation=40, color=COLORS["muted"])
    axs[3].set(
        xlabel="expected reading: true velocity . direction (m/s)",
        ylabel="Kasai reading (m/s)",
        xlim=(-0.1, 0.45),
        ylim=(-0.1, 0.45),
        aspect="equal",
    )
    axs[3].legend(loc="upper left", fontsize=8.5)
    titled(
        axs[3],
        "D   H4: is each projection's direction right?",
        "One dot per projection (8 caps x 5 petals), plug-flow core.\n"
        f"Image directions: plug centre {100 * ratios['plug, image directions']:.0f} % "
        f"(geometry: {100 * ratios['plug']:.0f} %).",
    )
    fig.suptitle(
        "Testing the hypotheses: 8 caps on two rings, Hadamard, fixed receive petals",
        x=0.01,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )

    if SAVE_FIG:
        fig3d.savefig(FIG_FOLDER / "noise_vs_no_noise_3d.png", dpi=120)
        fig.savefig(FIG_FOLDER / "hypothesis_tests.png", dpi=150)
    else:
        plt.show()
