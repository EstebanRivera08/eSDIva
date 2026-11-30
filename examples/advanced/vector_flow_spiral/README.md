# 3-D vector flow with a spiral of diverging caps

Doppler on its own measures only one component of the blood velocity. This study
recovers the full 3-D vector (vx, vy, vz) from a sparse matrix probe in four short steps.

## The probe

It uses the **252 diverging caps** of Haidour et al. (*Nature Communications*, 2025), the same
optimized aspheric cap fitted in `../multilens_element_fit.py`. In the paper the caps sit on
an 18 × 14 grid at 5.48 mm, which is 3.6 λ at 1 MHz. A periodic pitch that large produces
grating lobes. Here the caps go on a **golden-angle spiral** over the same area, with the same
mean pitch. No spacing repeats, so the ghosts never add in phase and they smear into a low,
diffuse floor.

![grid vs spiral](../../../docs/examples/assets/vfi_spiral_vs_grid.png)

## The idea

Each emission fires one central cap, which sends a diverging wave from the cap's virtual
source, 1.8 mm behind its surface. Four such waves are compounded into one frame. Doppler
measures how fast the round trip shortens, so one receiver measures one projection:

```
v_measured = v · (a_tx + a_rx) / 2
```

Listen with **five groups of caps**: the centre of the spiral and four outer petals (+x, +y,
−x, −y). That gives five projections of one vector, and a per-voxel least-squares fit
returns all three components.

## Run it

| Step | What it does |
|---|---|
| `step1_spiral_probe.py` | Builds the spiral and shows one point target imaged by the grid and by the spiral |
| `step2_flow_phantom.py` | Builds a tilted 3-D vessel with Poiseuille flow plus static tissue, one scatterer cloud per emission |
| `step3_acquire_rf.py` | Estimates the runtime on your machine, then runs a checkpointed `sequence_rf` into `out/<MACHINE>/` |
| `step4_vector_flow.py` | Beamforms each sub-aperture, runs Doppler, solves for the 3-D vector, and compares it with the truth |
| `step5_design_the_transmit.py` | Lesson, part 1: the insonification on paper (time budget, projection geometry, cap beam). Seconds |
| `step6_compare_transmits.py` | Lesson, part 2: simulates six designs without noise and with receiver noise, and checks step 5 |

```bash
uv run examples/advanced/vector_flow_spiral/step1_spiral_probe.py
uv run examples/advanced/vector_flow_spiral/step2_flow_phantom.py
uv run examples/advanced/vector_flow_spiral/step3_acquire_rf.py
uv run examples/advanced/vector_flow_spiral/step4_vector_flow.py
uv run examples/advanced/vector_flow_spiral/step5_design_the_transmit.py
uv run examples/advanced/vector_flow_spiral/step6_compare_transmits.py   # ~15 min on a laptop
```

## Lesson: choosing the insonification

Step 4 fired the 4 central caps and compounded them. Was that a good choice? Three
questions decide it, and step 5 answers each on paper before anything is simulated.

**1. How many transmits per frame?** Every emission waits for the deepest echo
(`PRF_max = c / 2 z_max` ≈ 11 kHz at 70 mm, so 10 kHz here). N transmits per frame share
that rate:

| N | Doppler PRF | aliasing limit | 8-frame ensemble | peak phase per frame |
|---|---|---|---|---|
| 1 | 10 kHz | 5.66 m/s | 0.8 ms | 16° |
| 4 | 2.5 kHz | 1.42 m/s | 3.2 ms | 64° |
| 8 | 1.25 kHz | 0.71 m/s | 6.4 ms | 127° |

The aliasing limit `c·PRF_doppler / 4f` uses the echo frequency measured on the
beamformed data (0.68 MHz on a 1 MHz probe). Keeping the peak phase per frame under
about 90° gives `N ≤ PRF_emission · c / (8 f v_max)` ≈ 5: a design margin, not a law.

**2. Where should the transmits come from?** A projection points along `(a_tx + a_rx)/2`.
Spreading the sources tilts `a_tx` and widens the angles. But each cap is a diverging
lens covering only about ±33°, so a far source barely reaches the vessel. The estimator
turns projection noise into velocity noise through `pinv(A)`, and two noise sources pull
the ring radius in opposite directions:

- **speckle** is the same in every projection, so only the geometry matters: wider is better;
- **receiver noise** grows as the cap's beam level toward the vessel drops: closer is better.

Neither curve has a minimum of its own. The best radius minimises their power sum, so it
depends on how loud each term is. Step 6 measures both on the central design and reads
off the optimum: at 20 dB blood SNR it is **7 mm**, practically the centre. The orientation
of the ring (facing the receive petals or between them) makes no difference.

![ring radius sweep](../../../docs/examples/assets/vfi_ring_radius_sweep.png)

**3. How are they fired?**
- *Compounded*: summed into one image, √n more SNR, but one direction.
- *One by one*: n directions, each at single-cap SNR.
- *Hadamard-coded*: every cap fires at every emission with ±1 drive signs (one row of a
  Hadamard matrix per emission), and the n single-cap images are decoded afterwards. That
  gives n directions **and** √n more SNR, provided the blood barely moves during the n
  emissions.

## What the simulation says

![transmit layouts](../../../docs/examples/assets/vfi_transmit_designs.png)

Six designs, each pair answering one question. **Receiver noise** is white and
independent on every channel. It is the same for every design, because it belongs to the
amplifier, not to the sequence. Its level is quoted where a user would read it: in the
step-4 image, the clutter-filtered blood echo stands **20 dB above the noise**.

Errors are per voxel over the vessel core, in % of the 50 cm/s peak velocity (bias ± SD,
the convention of vector-flow papers). The lateral SD is the mean over vx and vy.

| design | emissions | lateral SD, no noise | lateral SD, 20 dB | direction error, 20 dB |
|---|---|---|---|---|
| 4 central, compounded | 32 | 35 % | 76 % | 38° ± 30° |
| 4 central, one by one | 32 | 27 % | 65 % | 41° ± 31° |
| 4 central, Hadamard | 32 | 27 % | **40 %** | 30° ± 22° |
| 4 on the 7 mm ring, one by one | 32 | 24 % | 64 % | 43° ± 30° |
| 8 on the 7 mm ring, one by one | 64 | **15 %** | **20 %** | 21° ± 14° |
| 4 central, compounded, 16 frames | 64 | 21 % | 26 % | 23° ± 16° |

![per-voxel error of each design](../../../docs/examples/assets/vfi_transmit_comparison.png)

**Findings: the step 5 predictions that the simulation confirmed.**
- **Hadamard coding.** The paper model halves the receiver-noise term, which predicts
  √(27² + (59/2)²) ≈ 40 % lateral SD. The simulation gives 40 %. Without noise it matches
  "one by one" (27 %), so at 0.5 m/s and 2.5 kHz the motion during the 4 coded emissions
  costs nothing visible.
- **The best ring.** At 20 dB the optimum sits at 7 mm, and the model predicted 65 % there
  against 64 % simulated. Spreading the sources only pays once the receiver noise drops
  below the speckle term (the optimum reaches the -6 dB beam edge near a noise term of
  8 %).

**Hypotheses, each with the test that would settle it.** These rest on one phantom
realization and one noise seed.

| observation | hypothesis | test |
|---|---|---|
| 8 caps fired separately beat 4 central caps over 16 frames (20 % vs 26 %), at the same 64 emissions | Each transmit sees a different speckle realization, so 40 projections average more independent speckle | Fire the same 4 caps twice per frame: if the gain vanishes, it was speckle diversity, not count |
| Compounding is worse than one by one even without noise (35 % vs 27 %) | Compounded caps give one projection direction per receive group, 5 instead of 20 | Compare with the paper speckle gain (2.5 vs 1.2) over several seeds |
| Every design underestimates the lateral velocity, by 4–16 % of peak | Smoothing over the resolution cell (elevation, 1 mm voxels) plus the noise bias of the lag-1 estimator | A plug-flow control and a finer grid |
| The 8-cap design halves the aliasing limit (0.71 m/s) | Not a problem at 0.5 m/s; it is at 1 m/s | Repeat with `PEAK_VELOCITY = 1.0` |

**What to take away.** Design on paper first: the time budget, the projection geometry
and the transmit beam. Measure the two noise terms once, on the simplest design, then let
the model choose. At realistic blood SNR, central caps with more energy per image
(Hadamard, a longer ensemble) beat wider angles.

### What the literature does

Published vector-flow systems mostly combine three ideas:

- **Multi-angle least-squares Doppler**, the estimator used here: several transmit–receive
  angle pairs fitted to one vector (Yiu & Yu). Correia et al. (2016) did it in 3-D with
  tilted plane waves on a 1024-element matrix probe, at more than 4000 volumes/s.
- **Transverse oscillation** (DTU): the beamformer builds a lateral oscillation into the
  image, so the lateral velocity is measured like an axial one. In 3-D it is used on
  row–column arrays (Holbek et al.; Schou et al.; Stuart & Jensen).
- **Hadamard coding for SNR** (Tiran et al. 2015; Grondin et al. in 3-D; a 2025
  coded-vector-Doppler preprint). It is known to be sensitive to motion during decoding.
  The step 6 run tests that directly.

Two more results bear on this lesson. Coherent compounding biases Doppler low under
motion (Ekroll et al.). Sparse spirals work for 3-D vector flow (Rossi, Ramalli et al.
2020, a 256-element density-tapered spiral); density tapering is the natural next step
for this probe.

Sources: [Yiu & Yu](https://www.pubmed.gov/27824557/) ·
[Correia et al. 2016](https://publications.polymtl.ca/4830/1/2016_Correia_4D_ultrafast_ultrasound_flow_imaging.pdf) ·
[Holbek et al.](https://backend.orbit.dtu.dk/ws/files/118016566/Holbek_et_al_v2.pdf) ·
[Schou et al. 2019](https://ewh.ieee.org/conf/ius/2019/media/files/0308.pdf) ·
[Stuart & Jensen 2019](https://ewh.ieee.org/conf/ius/2019/media/files/0521.pdf) ·
[Tiran et al. 2015](https://www.doi.org/10.1088/0031-9155/60/21/8549) ·
[Grondin et al.](https://pubmed.ncbi.nlm.nih.gov/30523875/) ·
[Hadamard-coded vector Doppler (2025)](https://arxiv.org/pdf/2504.17251) ·
[READI: Hadamard decoding and motion](https://arxiv.org/pdf/2509.08781) ·
[Ekroll et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5999343) ·
[Rossi, Ramalli et al. 2020](https://repository.tudelft.nl/record/uuid:76b3da5a-33d8-4e52-b502-67f87bc8357c)

Step 6 caches its results in `out/<MACHINE>/transmit_designs.pkl`, with the settings
that produced them; they are recomputed when the settings change (delete the file after
changing the code).

## Laptop or desktop: `settings.py`

Every size knob lives in `settings.py`. To switch computers, change one word there:

```python
MACHINE = "laptop"   # or "desktop"
```

| Setting | laptop | desktop | What it buys |
|---|---|---|---|
| `CAP_SUBDIVISION` | 8 | 20 | 20 reproduces the cap's measured beam (8 prints an under-resolution warning) |
| `N_BLOOD`, `N_TISSUE` | 1 500 each | 15 000 each | about 10 scatterers per resolution cell: real speckle |
| `ENSEMBLE` | 8 | 32 | lower velocity noise |
| `VOXEL_MM` | 1 mm | 0.5 mm | finer vectors (beamforming costs 4×) |
| `PHANTOM_SEEDS` | 1 phantom | 3 phantoms | the spread between phantoms, needed to settle the hypotheses above |

The laptop run takes about half an hour; step 3 prints its own estimate for your
machine before starting. Each machine writes to its own `out/<MACHINE>/` folder. The RF
checkpoints refuse data from other settings, and step 6 recomputes its results whenever
the settings change, so a desktop run never reuses laptop numbers. The RF checkpoint
does not track the impulse responses, so delete `out/` after changing the pulse.
