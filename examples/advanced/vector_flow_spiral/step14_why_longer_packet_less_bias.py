"""
Step 14: why does a longer Doppler packet lower the systematic error?

Step 13: 16 frames instead of 8 lowered the systematic error (size of the mean error
vector over the vessel core) from 17 to 14 %, and keeping the 8-frame clutter cutoff did
not undo it. So the gain comes from the packet length itself. Two discriminating tests,
on the best design (16 caps all summed, centre + 8 overlapping receive petals):

- WHERE the averaging happens. A: Kasai on 16 frames (R(1) summed over all frame
  pairs, then one arg). B: Kasai on each 8-frame half, the two velocity maps averaged.
  Same frames, same cutoff (the mean of each 8-frame half removed). If B is as good as
  A, more frames act like more independent maps averaged afterwards; if only A gains,
  the arg of a short, noisy R(1) is itself biased (a nonlinear estimator bias that
  averaging R(1) before the arg removes).
- WHAT flow. Parabolic and plug flow (step 9 control: no velocity gradient inside a
  resolution cell). If plug flow also gains, the cause is not the mix of speeds in a
  cell.

Both with and without receiver noise, so receiver noise can be ruled in or out.

    uv run examples/advanced/vector_flow_spiral/step14_why_longer_packet_less_bias.py
"""

import pickle

import numpy as np

from step1_spiral_probe import decode, hadamard_coded, make_simulator
from step2_flow_phantom import PEAK_VELOCITY, build_phantom, true_velocity
from step4_vector_flow import (
    SEGMENTS,
    add_receiver_noise,
    fit_vectors,
    measure_projections,
    tube_segment,
    vessel_core,
)
from step9_hypothesis_tests import (
    PHANTOM_FOLDER,
    RESULTS_FILE as STEP9_RESULTS,
    centre_ratio,
)
from step11_more_caps_per_frame import CAPS, group_transmits, positions
from step12_overlapping_receive import NOISY, RECEIVES, TRANSMITS, petals
from step13_longer_packet import FIXED_CUTOFF, LONG_PACKET
from settings import OUT, PACKET, SETTINGS

RESULTS_FILE = OUT / "why_longer_packet.pkl"
TRANSMIT = "16 caps, all summed"
RECEIVE = list(RECEIVES)[1]  # centre + 8 overlapping 90 deg
PROFILES = ("parabolic", "plug")
REGIMES = ("no noise", NOISY)


def acquire(profile):
    """Checkpointed Hadamard RF of the 16 caps over LONG_PACKET frames, one flow profile.
    The parabolic one is the step-13 acquisition."""
    events = group_transmits([[c] for c in CAPS])
    scatterers, amplitudes = build_phantom(len(events) * LONG_PACKET, profile=profile)
    folder = f"RF_16_caps_Hadamard_{LONG_PACKET}_frames"
    rf, coords = make_simulator(positions).sequence_rf(
        scatterers,
        amplitudes,
        hadamard_coded(events) * LONG_PACKET,
        out_path=PHANTOM_FOLDER
        / (folder if profile == "parabolic" else f"{folder}_plug"),
    )
    return rf, coords, events


def velocity(received, coords, events, first, frames):
    """Fitted 3-D velocity from `frames` frames starting at `first`, 8-frame cutoff."""
    n = len(events)
    part = slice(first * n, (first + frames) * n)
    measured, directions, power, voxels, _, _ = measure_projections(
        received[part],
        {**coords, "t0_per_event": coords["t0_per_event"][part]},
        events,
        TRANSMITS[TRANSMIT],
        petals(*RECEIVES[RECEIVE]),
        clutter_filter=FIXED_CUTOFF,
        directions="image",
    )
    return fit_vectors(measured, directions, power)[0], voxels


def systematic(v, voxels, profile):
    """Size of the mean error vector over the vessel core, % of peak, mean of the three
    tube thirds (the step-4 score, against the flow actually simulated), and the speed
    measured on the axis / true."""
    core, segment = vessel_core(voxels), tube_segment(voxels)
    error = 100 * (v - true_velocity(voxels, profile)) / PEAK_VELOCITY
    bias = np.mean(
        [np.linalg.norm(error[core & (segment == k)].mean(axis=0)) for k in range(3)]
    )
    return bias, 100 * centre_ratio(v, voxels, profile)


if __name__ == "__main__":
    assert len(SEGMENTS) == 3
    stamp = {**SETTINGS, "design": (TRANSMIT, RECEIVE)}
    cache = pickle.loads(RESULTS_FILE.read_bytes()) if RESULTS_FILE.exists() else {}
    if cache.get("settings") != stamp:
        cache = {"settings": stamp, "results": {}}
    results = cache["results"]
    sigma = pickle.loads(STEP9_RESULTS.read_bytes())["sigma"]

    for profile in PROFILES:
        rf, coords, events = acquire(profile)
        for regime, level in zip(REGIMES, (0.0, sigma)):
            if (profile, regime) in results:
                continue
            print(f"{profile}, {regime}")
            received = decode(add_receiver_noise(rf, level), len(events))
            first_half, voxels = velocity(received, coords, events, 0, PACKET)
            second_half, _ = velocity(received, coords, events, PACKET, PACKET)
            whole, _ = velocity(received, coords, events, 0, LONG_PACKET)
            results[profile, regime] = {
                f"frames 1-{PACKET}": systematic(first_half, voxels, profile),
                f"frames {PACKET + 1}-{LONG_PACKET}": systematic(
                    second_half, voxels, profile
                ),
                "B: two 8-frame maps averaged": systematic(
                    (first_half + second_half) / 2, voxels, profile
                ),
                f"A: Kasai on {LONG_PACKET} frames": systematic(whole, voxels, profile),
            }
            RESULTS_FILE.write_bytes(pickle.dumps(cache))

    print(f"\n{TRANSMIT}, {RECEIVE}, {PACKET}-frame clutter cutoff")
    print(f"{'flow':10s}{'regime':12s}{'estimate':32s}systematic  centre")
    for (profile, regime), rows in results.items():
        for name, (bias, centre) in rows.items():
            print(
                f"{profile:10s}{regime[:10]:12s}{name:32s}{bias:8.1f} %{centre:7.0f} %"
            )
