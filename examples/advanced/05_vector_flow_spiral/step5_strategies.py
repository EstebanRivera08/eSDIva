"""
Step 5: from the simplest to the best design, one change at a time.

Every design keeps the previous one and changes one thing, chosen to fix the flaw the
previous one showed. All with receiver noise, all on the RF of step 3 (no new
simulation).

1. 4 central caps coherently compounded, centre + 4 petals. The simplest design: do the receive
   petals alone give enough angles? The caps sit together, so a_tx barely tilts.
2. 8 caps on two rings, kept apart (Hadamard-decoded): 8 transmit angles x 5 petals =
   40 projections. Many angles, but each projection images through a sparse
   transmit-receive pair, whose diffuse floor (step 1) spreads blood echo far outside
   the vessel: false arrows.
3. The same 8 caps coherently compounded before the petals. A spread transmit aperture adds its own
   floor suppression to the receive one (a two-way floor), so the false arrows drop.
   Only 5 projections are left.
4. k-shift directions instead of mean-path ones. The mean path, (a_tx + a_rx) / 2
   from the geometry, overestimates the lateral part of each direction, which
   flattens the profile (a systematic error). The k shift, the phase step between
   neighbouring voxels of the image itself, does not.
5. 16 caps per frame, all coherently compounded: twice the transmit energy and floor suppression,
   at half the frame rate.
6. 8 overlapping receive petals (90 degrees wide, every 45) instead of 4: more
   receive angles for the same transmits.
7. 16 frames instead of 8, the clutter cutoff of 8 frames kept (the mean of each
   8-frame half removed). New looks in time, where step 6's angles stop helping.

Control for design 7: is the gain from more frames, or from pooling R(1) before its
angle? Kasai on each 8-frame half, the two velocity maps averaged, uses the same
frames but takes the angle twice.

Results go to out/<MACHINE>/ladder.pkl for step 6: the fitted maps of every design, and
their scores. `--figures` redraws the figures and rescores from those maps, with no
beamforming (seconds instead of minutes).

    uv run examples/advanced/05_vector_flow_spiral/step5_strategies.py
    uv run examples/advanced/05_vector_flow_spiral/step5_strategies.py --figures
"""

# %% Setup.
import pickle
import sys
from typing import NamedTuple

import numpy as np

from settings import OUT, PACKET, SETTINGS
from step2_design_transmits import DESIGNS, decode
from step3_acquire_rf import acquire
from step4_doppler_and_receive import (
    add_receiver_noise,
    fit,
    measure,
    petals,
    receiver_noise_sigma,
)

RESULTS_FILE = OUT / "ladder.pkl"


class Strategy(NamedTuple):
    design: str  # the acquisition of step 3
    frames: int
    compounded: bool  # caps coherently compounded into one image, or kept apart
    sectors: int  # outer receive petals, 90 degrees wide each
    k_shift: bool  # direction from the k shift (True) or the mean path (False)
    title: str


# %% The seven designs, each changing one thing.
STRATEGIES = [
    Strategy(
        "4 central caps",
        PACKET,
        True,
        4,
        False,
        "Design 1: is the simplest design enough?",
    ),
    Strategy(
        "8 caps on two rings",
        PACKET,
        False,
        4,
        False,
        "Design 2: do transmit angles help?",
    ),
    Strategy(
        "8 caps on two rings",
        PACKET,
        True,
        4,
        False,
        "Design 3: compound the caps, lower the floor?",
    ),
    Strategy(
        "8 caps on two rings",
        PACKET,
        True,
        4,
        True,
        "Design 4: k-shift directions?",
    ),
    Strategy(
        "16 caps on two rings", PACKET, True, 4, True, "Design 5: more caps per frame?"
    ),
    Strategy(
        "16 caps on two rings", PACKET, True, 8, True, "Design 6: more receive angles?"
    ),
    Strategy(
        "16 caps on two rings", 2 * PACKET, True, 8, True, "Design 7: more frames?"
    ),
]


# %% Estimate the velocity map of one design.
def estimate(rf, coords, events, strategy, first=0):
    """Fitted velocity, flow power and misfit of one design, from frame `first` on."""
    n = len(events)
    part = slice(first * n, (first + strategy.frames) * n)
    groups = [range(n)] if strategy.compounded else [[i] for i in range(n)]
    measured, directions, power, voxels, axes = measure(
        rf[part],
        {**coords, "t0_per_event": coords["t0_per_event"][part]},
        events,
        groups,
        petals(strategy.sectors),
        strategy.k_shift,
    )
    return fit(measured, directions, power), voxels, axes


# %% Run: score every design (or redraw from the cache with --figures).
if __name__ == "__main__":
    from helpers import (
        save,
        score,
        step5_designs_figure,
        step5_figure,
        step5_numbers_figure,
    )
    from step4_doppler_and_receive import positions

    sketches = []
    for strategy in STRATEGIES:
        design = DESIGNS[strategy.design]
        n = len(design.caps)
        receive = f"centre + {strategy.sectors} petals"
        projections = (1 if strategy.compounded else n) * (strategy.sectors + 1)
        sketches.append(
            {
                "title": strategy.title,
                "caption": (
                    f"TX: {n} caps, {'Hadamard' if design.coded else 'one by one'}, "
                    f"{strategy.frames} frames\n"
                    f"RX: {receive} -> {projections} projections\n"
                    f"direction: {'k shift' if strategy.k_shift else 'mean path'}"
                ),
                "caps": design.caps,
                "coded": design.coded,
                "compounded": strategy.compounded,
                "sectors": strategy.sectors,
            }
        )
    save(step5_designs_figure(positions, sketches), "step5_designs")

    if "--figures" in sys.argv:  # redraw from the maps of the last full run
        saved = pickle.loads(RESULTS_FILE.read_bytes())
        if saved["settings"] != SETTINGS:
            sys.exit(
                "settings.py changed since the last full run: run without --figures"
            )
        # Keyed by position, so renamed titles still find their maps.
        maps = dict(zip((s.title for s in STRATEGIES), saved["maps"].values()))
        mean_map = saved["control map"]
        voxels, axes = saved["voxels"], saved["axes"]
    else:
        sigma = receiver_noise_sigma(*acquire(DESIGNS["4 central caps"]))
        maps = {}
        for name, design in DESIGNS.items():
            rf, coords, events = acquire(design)
            rf = add_receiver_noise(rf, sigma)
            if design.coded:
                rf = decode(rf, len(events))
            for strategy in (s for s in STRATEGIES if s.design == name):
                print(strategy.title)
                maps[strategy.title], voxels, axes = estimate(
                    rf, coords, events, strategy
                )
            if name == "16 caps on two rings":
                halves = [
                    estimate(
                        rf, coords, events, STRATEGIES[-1]._replace(frames=PACKET), f
                    )
                    for f in (0, PACKET)
                ]
                mean_map = (halves[0][0][0] + halves[1][0][0]) / 2

    # Scores are cheap: always recomputed from the maps, so a new score needs no rerun.
    results = {title: score(*fitted, voxels) for title, fitted in maps.items()}
    for title, numbers in results.items():
        print(
            title,
            {k: round(float(v), 1) for k, v in numbers.items() if np.ndim(v) == 0},
        )
    fitted = maps[STRATEGIES[-1].title]
    control = score(mean_map, *fitted[1:], voxels)["systematic"]
    print(f"design 7, two 8-frame maps averaged: systematic {control:.1f} %")
    shown = [(title, maps[title], results[title]) for title in maps]

    RESULTS_FILE.write_bytes(
        pickle.dumps(
            {
                "settings": SETTINGS,
                "maps": maps,  # (velocity, flow power, misfit) of every design
                "control map": mean_map,
                "scores": results,
                "control": control,
                "best": fitted,
                "voxels": voxels,
                "axes": axes,
            }
        )
    )
    save(step5_figure(shown, axes), "step5_ladder")
    save(step5_numbers_figure(results), "step5_numbers")
