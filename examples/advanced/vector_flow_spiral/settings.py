"""
How big the simulation is: the only file to edit when you change computer.

Set MACHINE to "laptop" for a quick run that checks everything works (about half an
hour for all six steps), or to "desktop" for the realistic run that the conclusions
need (hours: step 3 prints its own estimate before starting).

What each number buys, and what it costs:

- CAP_SUBDIVISION: patches across each cap. 8 is coarse (a warning says so); 20
  reproduces the cap's measured beam. Costs little: time grows with scatterers, not patches.
- N_BLOOD, N_TISSUE: scatterers. Speckle needs about 10 per resolution cell (about
  1 mm^3 here), so about 15 000 in the vessel. Time grows in proportion.
- ENSEMBLE: frames per Doppler estimate. More frames, lower velocity noise; time
  grows in proportion.
- VOXEL_MM: lateral voxel of the beamformed volume. Halving it costs 4x in beamforming.
- PHANTOM_SEEDS: one random phantom per seed. One phantom cannot tell a 20 % effect
  from speckle luck; three or more give the spread between realizations.

Every machine writes to its own folder, out/<MACHINE>, so a desktop run never
mixes with laptop results.
"""

from pathlib import Path

MACHINE = "laptop"  # "laptop" or "desktop"

if MACHINE == "laptop":
    CAP_SUBDIVISION = 8
    N_BLOOD = 1_500
    N_TISSUE = 1_500
    ENSEMBLE = 8
    VOXEL_MM = 1.0
    PHANTOM_SEEDS = [2026]
elif MACHINE == "desktop":
    CAP_SUBDIVISION = 20
    N_BLOOD = 15_000
    N_TISSUE = 15_000
    ENSEMBLE = 32
    VOXEL_MM = 0.5
    PHANTOM_SEEDS = [2026, 2027, 2028]
else:
    raise ValueError(f'MACHINE must be "laptop" or "desktop", not {MACHINE!r}')

OUT = Path(__file__).parent / "out" / MACHINE
SETTINGS = {
    "cap subdivision": CAP_SUBDIVISION,
    "blood scatterers": N_BLOOD,
    "tissue scatterers": N_TISSUE,
    "ensemble": ENSEMBLE,
    "voxel (mm)": VOXEL_MM,
    "phantom seeds": PHANTOM_SEEDS,
}
