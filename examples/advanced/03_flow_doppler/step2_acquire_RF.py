"""
Step 2 — acquire the three sequences.

Each arm is one `sequence_rf` call over a moving phantom, checkpointed to its own
folder. The three share phantom, probe, pulse and Doppler PRF; they differ only
in how the emissions are spent (A conventional, B ultrafast, C long-ensemble).

The one subtlety: each arm moves the blood at its own rate, so the phantom is
rebuilt per arm. The compounded arms fire all `N_ANGLES` angles back to back, so
consecutive emissions are `1/(N_ANGLES·PRF_doppler)` apart; the conventional arm
sends one beam per slow-time sample (`1/PRF_doppler` apart) and orders events
line-major (a whole packet on one line, then the next). Get this wrong and every
velocity in one arm scales by `N_ANGLES` — a bookkeeping error dressed as physics.

`sequence_rf` over a hand loop buys checkpointing (a crash costs one emission), a
config fingerprint that refuses to mix two flows into one store, and
`t0_per_event` for the beamformer — which matters at 936 emissions.

Run with:
    uv run examples/advanced/03_flow_doppler/step2_acquire_RF.py
"""

# %% Setup.
import time

from step1_define_flow_phantom import (
    ARMS,
    E_LONG,
    E_SHORT,
    N_EMISSIONS_A,
    N_EMISSIONS_B,
    N_EMISSIONS_C,
    PRF_DOPPLER,
    PRF_EMISSION,
    RF_DIRS,
    build_phantom,
    build_simulator,
    compound_events,
    focused_events,
)

from esdiva.utilities import estimate_sequence_runtime

sim, tx, rx = build_simulator()

# %% The three sequences, each with its own clock for the blood (moving scatterers, Learn 11).
# Per arm: (events, how many emissions, the rate the blood advances at).
# The conventional arm advances at PRF_DOPPLER because it fires one beam per
# slow-time sample; the compounded arms advance at the faster emission PRF.
plans = {
    "A": (focused_events(tx, E_SHORT), N_EMISSIONS_A, PRF_DOPPLER),
    "B": (compound_events(tx, E_SHORT)[0], N_EMISSIONS_B, PRF_EMISSION),
    "C": (compound_events(tx, E_LONG)[0], N_EMISSIONS_C, PRF_EMISSION),
}

# %% Simulate each sequence, saving every emission.
total_start = time.perf_counter()
for arm, (events, n_em, prf) in plans.items():
    info = ARMS[arm]
    print(f"{info['label']}: {n_em} emissions, {info['ensemble']} slow-time samples")
    assert len(events) == n_em, f"arm {arm}: {len(events)} events != {n_em}"

    positions, amplitudes, truth = build_phantom(n_em, prf)

    # Size it on this machine first. Cost per emission is a property of the
    # hardware, so a timing quoted from any other computer - including this
    # repo's docs - is not a prediction for yours.
    estimate_sequence_runtime(sim, positions, n_em)

    RF_DIRS[arm].parent.mkdir(parents=True, exist_ok=True)
    sim.sequence_rf(positions, amplitudes, events, out_path=RF_DIRS[arm])

print(f"All three done in {(time.perf_counter() - total_start) / 60:.1f} min")
