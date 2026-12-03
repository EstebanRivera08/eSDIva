"""
How big the simulation is: the only file to edit when you change computer.

Set MACHINE to "laptop" for a quick run that checks everything works (about half an
hour for all six steps), or to "desktop" for the realistic run that the conclusions
need (about an hour: step 3 prints its own estimate before starting).

What each number buys, and what it costs:

- CAP_SUBDIVISION: patches across each cap. 8 is coarse (a warning says so); 20
  reproduces the cap's measured beam. Costs little: time grows with scatterers, not patches.
- N_BLOOD, N_TISSUE: scatterers. Speckle needs about 10 per resolution cell (about
  1 mm^3 here), so about 25 000 in the 2 500 mm^3 vessel. Tissue only feeds the clutter
  filter, so it can stay sparser. Time grows in proportion.
- PACKET: Doppler packet size, the frames behind one velocity estimate. More frames,
  lower velocity noise and a lower clutter cutoff; time grows in proportion.
- VOXEL_MM: lateral voxel of the beamformed volume. Halving it costs 4x in beamforming.
- PHANTOM_SEEDS: one random phantom per seed. One phantom cannot tell a 20 % effect
  from speckle luck; three or more give the spread between realizations.

Every machine writes to its own folder, out/<MACHINE>, so a desktop run never
mixes with laptop results.
"""

import os
from pathlib import Path

# "laptop" or "desktop"; ESDIVA_MACHINE=desktop picks the desktop without editing.
MACHINE = os.environ.get("ESDIVA_MACHINE", "laptop")

if MACHINE == "laptop":
    CAP_SUBDIVISION = 8
    N_BLOOD = 2_500
    N_TISSUE = 1_500
    PACKET = 8
    VOXEL_MM = 1.0
    PHANTOM_SEEDS = [2026]
elif MACHINE == "desktop":
    CAP_SUBDIVISION = 20
    N_BLOOD = 25_000
    N_TISSUE = 15_000
    PACKET = 8  # same sequence as the laptop: only the fidelity changes
    VOXEL_MM = 0.5
    PHANTOM_SEEDS = [2026]
else:
    raise ValueError(f'MACHINE must be "laptop" or "desktop", not {MACHINE!r}')

OUT = Path(__file__).parent / "out" / MACHINE
FIGURE_SUFFIX = "" if MACHINE == "laptop" else f"_{MACHINE}"  # step2_..._desktop.png
SETTINGS = {
    "cap subdivision": CAP_SUBDIVISION,
    "blood scatterers": N_BLOOD,
    "tissue scatterers": N_TISSUE,
    "packet": PACKET,
    "voxel (mm)": VOXEL_MM,
    "phantom seeds": PHANTOM_SEEDS,
}
