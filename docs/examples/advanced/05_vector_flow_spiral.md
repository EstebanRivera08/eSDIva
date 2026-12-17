---
icon: lucide/move-3d
---

# 5. 3-D vector flow with a spiral of diverging caps

[Scripts on GitHub](https://github.com/EstebanRivera08/eSDIva/tree/main/examples/advanced/05_vector_flow_spiral)

Doppler on its own measures one component of the blood velocity. This study recovers
the full 3-D vector (vx, vy, vz) with a sparse matrix probe, in six steps and a movie. Each step
opens with a question, the code answers it, and one figure shows the answer.

```bash
uv run examples/advanced/05_vector_flow_spiral/step1_probe_and_phantom.py   # seconds
uv run examples/advanced/05_vector_flow_spiral/step2_design_transmits.py    # seconds
uv run examples/advanced/05_vector_flow_spiral/step3_acquire_rf.py          # the long one (~12 min laptop)
uv run examples/advanced/05_vector_flow_spiral/step4_doppler_and_receive.py
uv run examples/advanced/05_vector_flow_spiral/step5_strategies.py          # processing only; --figures: redraw in seconds
uv run examples/advanced/05_vector_flow_spiral/step6_conclusion.py
uv run examples/advanced/05_vector_flow_spiral/step7_video.py                # the 3-D movie
```

Steps 4 to 6 reuse the RF that step 3 saves; they never simulate again. The caps are
the fitted lens of study 4 and the Doppler chain is the package's (`RF2IQ`, `DAS`, `svd_clutter_filter`, `kasai_velocity`, Learn 11). The figure
code lives in `figures.py` and the scoring against the known flow in `scoring.py`,
so the step scripts show the eSDIva calls and the physics.

**Before you start.** This study builds on diverging waves (Learn 04), IQ (Learn 06), delay-and-sum (Learn 09), coherent compounding (Learn 10), Doppler with the Kasai estimator (Learn 11) and sparse arrays (feature example `sparse_spiral_array.py`). The `learn/` lessons explain each idea from scratch.

## Step 1: the probe and the phantom

**What does a point look like through the probe?** The multilens probe of Haidour et al.
(2025) puts 252 diverging caps on an 18 × 14 grid with a 5.48 mm pitch: 3.6 wavelengths
at 1 MHz. A pitch that large repeats the receive phase pattern in other directions, so
a point gets bright copies, the grating lobes. The same caps on a golden-angle spiral,
over the same area, repeat no spacing: the copies never add in phase and spread into a
low, even floor. That floor is the price of a sparse probe, and it comes back in step 5.

**Where does the wave come from?** Each cap is a diverging lens. Its wave looks as if it came
from a point 2.4 mm behind its surface, its phase centre (found from the cap's own field;
feature example `lens_phase_center.py`), and the beamformer listens from there too.

**What flow?** A straight vessel, 8 mm wide, 50 mm long, 50 mm deep, tilted 65° from the
beam and turned 30° out of the x axis, so the flow has all three components. Parabolic
(Poiseuille) profile, 0.5 m/s on the axis, still tissue around it. eSDIva has no
slow-time clock: each emission gets its own scatterer cloud, with the blood moved since
the previous emission.

![step 1](../expected/advanced/05_vector_flow_spiral/step1_probe_and_phantom.png)

## Step 2: design the transmits on paper

**How many emissions per frame?** Each emission waits for the deepest echo, so the
emission rate is 10 kHz. With N emissions per frame the Doppler PRF is 10 kHz / N. It
sets the window of speeds one projection can measure:

- top: the Nyquist velocity `c·PRF / (4f)`; faster blood turns the echo phase by more
  than half a cycle per frame and wraps;
- bottom: the clutter filter, which subtracts each voxel's mean over the packet; blood
  whose phase turns slower than about `PRF / (2 × frames)` goes with the tissue.

| Emissions per frame | Doppler PRF | Nyquist velocity | 8-frame packet |
|---|---|---|---|
| 4 | 2.5 kHz | 1.42 m/s | 3.2 ms |
| 8 | 1.25 kHz | 0.71 m/s | 6.4 ms |
| 16 | 0.62 kHz | 0.35 m/s | 12.8 ms |

`f` is the echo frequency measured on the beamformed data, 0.67 MHz, not the 1 MHz drive.

**From where?** One transmit–receive pair measures one projection of the velocity,
`v · (a_tx + a_rx) / 2`, with `a_tx` and `a_rx` the unit vectors from the source and from
the receiver to the blood. Sources spread over the probe tilt `a_tx`: more angles. But a
cap's beam covers only ±33°, a disc of 32 mm radius at the vessel, so the caps go on
rings at ½ and ¾ of that radius.

**Fired how?** Coherently compounded into one image (more SNR, one angle), one by one (one angle per cap),
or Hadamard-coded (Tiran et al. 2015): every cap fires at every emission with a +1 or −1
sign, and the single-cap images are decoded afterwards. One angle per cap *and* √n more
SNR, as long as the blood barely moves during the n emissions.

**Can caps fire together, as one bigger source?** Not with the delay law used here. The group
is delayed so its waves seem to leave from one point behind it, and the beamformer
assumes that point. But each cap still sends its own spherical wave, and the waves agree
with the assumed one only along each cap's own ray; elsewhere the echo comes back late.
A point at 50 mm images at 50.0 mm with one cap, at 51.8 mm with two caps fired
together, and at 51.0 mm, smeared and split, with four. So each cap is decoded on its
own (one source per image), and more caps per frame means more emissions per frame.

Three designs come out of this: 4 central caps; 8 caps on two rings (Hadamard); 16 caps
on two rings (Hadamard, 16 frames, so step 5 can also test a longer packet).

![step 2](../expected/advanced/05_vector_flow_spiral/step2_transmit_design.png)

## Step 3: acquire the RF

`sequence_rf(out_path=...)` simulates every emission of the three designs and saves each
one as it goes, so a stopped run resumes and a finished one is just read back. The
figure checks the data before any Doppler: the timing of each design, one beamformed
frame, and one cap's echo frame after frame, where still tissue repeats and the moving
blood does not.

![step 3](../expected/advanced/05_vector_flow_spiral/step3_acquisition.png)

**From that echo to one velocity.** The second figure follows the beamformed echo on a
short depth line through one voxel near the vessel centre, over the 8 frames (A).
Subtracting the mean over the packet, which holds the still tissue, leaves the blood (B):
its echo slides a little deeper every frame, about 0.8 mm over the packet. The slide per
frame is the phase step between frames; Kasai's estimator averages those steps (the angle
of R(1), the mean of each frame times the conjugate of the previous one), and shift over
time is the speed along the voxel's projection direction (C): 0.23 m/s measured, 0.18 m/s
true. This is what step 4 does in every voxel.

![step 3: from echo to velocity](../expected/advanced/05_vector_flow_spiral/step3_echo_to_velocity.png)

## Step 4: Doppler, and how to get three components

**What do the full aperture and Kasai measure?** Each frame is beamformed and turned into
IQ; the clutter filter subtracts each voxel's mean over the packet. Kasai's estimator
(Kasai et al. 1985) reads the phase the echo turns between frames: blood moving at `v`
along `d = (a_tx + a_rx)/2` turns it by `4π f v / (c PRF)`. With every cap listening, `d`
points straight down: the full aperture measures one component, roughly the axial one.

**How do we get the other components?** Listen with groups of caps that look from
different angles: the centre and four outer petals give five projections of one vector.
A least-squares fit per voxel, each projection weighted by its blood echo power, returns
(vx, vy, vz) (the multi-angle estimator of Yiu & Yu 2016). Panel B of the figure draws
it for one voxel: each group k measures `m_k = v · d_k`, and the five equations
`[d_1; …; d_5] v = [m_1; …; m_5]` are solved for the three components. `d_k` does not
point at group k: it halves the angle between the ray to the transmit source and the ray
to group k, since the round trip changes by both legs.

**Where does a projection's direction come from?** Two ways, named after what they
use. *Mean path*: from the geometry, `(a_tx + a_rx)/2`, the mean of the transmit and
receive rays. *k shift*: from the image itself: the echo phase turns by `k · dr` when the blood moves `dr`, with
`k` the image's local spatial frequency. `k` is the phase step between neighbouring voxels,
the spatial twin of Kasai's estimator (Loupas et al. 1995 do this along depth).

**Receiver noise:** white noise on every channel, set so the blood stands 20 dB above it
in the 4-central-caps image, the same level for every design.

![step 4](../expected/advanced/05_vector_flow_spiral/step4_doppler.png)

## Step 5: from the simplest to the best design

Each design changes one thing, chosen to fix the flaw of the previous one. All with
receiver noise, on the RF of step 3. Errors are in % of the 0.5 m/s peak, over the vessel
core (true speed above half the peak), averaged over the three thirds of the tube:
*random* = spread of the lateral components, *systematic* = length of the mean error
vector. *Precision* = shown 2 mm arrows that sit on real flow; *recall* = share of the
vessel that shows an arrow.

| Design | Change | Random | Systematic | Precision | Recall |
|---|---|---|---|---|---|
| 1 | 4 central caps coherently compounded, centre + 4 petals | 53 % | 14 % | 95 % | 53 % |
| 2 | 8 caps on two rings, kept apart: 40 projections | 14 % | 28 % | 32 % | 99 % |
| 3 | the 8 caps coherently compounded before the petals | 26 % | 25 % | 89 % | 92 % |
| 4 | k-shift directions instead of mean-path ones | 27 % | 17 % | 88 % | 88 % |
| 5 | 16 caps per frame, all coherently compounded | 21 % | 18 % | 76 % | 99 % |
| 6 | 8 overlapping 90° receive petals | 18 % | 18 % | 77 % | 99 % |
| 7 | 16 frames, the 8-frame clutter cutoff kept | 13 % | 15 % | 76 % | 100 % |

What each design fires, how it combines the caps and how it listens, at a glance:

![step 5: the seven designs](../expected/advanced/05_vector_flow_spiral/step5_designs.png)

The flow each design measures, cut along the vessel:

![step 5](../expected/advanced/05_vector_flow_spiral/step5_ladder.png)

Every number behind the ranking: the error of each velocity component (mean ± SD), the
direction error, the systematic error per third of the tube, and detection:

![step 5: the numbers](../expected/advanced/05_vector_flow_spiral/step5_numbers.png)

## Step 6: why is design 7 the best?

- **1 → 2, transmit angles.** Design 1 gets its angles from receive only and misses half
  the vessel. Eight spread caps, each its own projection, lower the random error four
  times, but two-thirds of the shown arrows sit outside the vessel: blood echo leaking
  through the sparse probe's low, even floor (step 1).
- **2 → 3, compound the caps.** A spread transmit aperture adds its own floor suppression to
  the receive one. Precision jumps from 32 to 89 %; with 5 projections instead of 40, the
  random error doubles.
- **3 → 4, k-shift directions.** The mean path overestimates the lateral part of each
  direction, which reads as a flattened profile. Measuring `k` in each image cuts the
  systematic error from 25 to 17 %.
- **4 → 6, more caps, more receive angles.** Both bring the random error back down.
- **6 → 7, more frames.** New looks in time, as the blood moves on between frames: the
  random error falls by about √2. The systematic error also falls, 18 → 15 %. Step 5
  checks why: the same 16 frames processed as two 8-frame velocity maps, then averaged,
  give 16.9 %, no gain. So the gain comes from pooling R(1) over more frames before
  taking its angle.
- The cost of design 7: a 25.6 ms packet, half the volume rate of design 6.

![step 6](../expected/advanced/05_vector_flow_spiral/step6_conclusion.png)
![design 7 along and across the vessel](../expected/advanced/05_vector_flow_spiral/step6_best_design.png)

## Step 7: the whole study in one movie

A 20-second sketch of design 7, not a timed replay. The blood flows; a few emissions of
the 16 caps go out with their Hadamard signs (red +1, blue −1); the centre and 8 petals
listen. Then one scatterer: its velocity (white) and, in each group's colour, the
projection that group measures, the Doppler part of the story. Nine projections, three
unknowns: the fit turns them into one vector, and the scatterers fade into the measured
vectors of every voxel, next to the true flow in white. Nothing is simulated again: the
movie reads the phantom of step 1 and the vectors step 5 saved. The waves are drawn, not
computed: each is the ±33° cap of a sphere around its cap's phase centre.

<video controls muted loop playsinline preload="metadata" style="width:100%;max-width:720px;display:block;margin:0 auto">
  <source src="../../expected/advanced/05_vector_flow_spiral/step7_vector_flow.mp4" type="video/mp4">
</video>

## What you can observe in this example

- Step 1: the regular grid paints bright copies of the point; the spiral spreads them
  into a low, even floor. Keep that floor in mind: it is where the arrows outside the
  vessel come from in step 5.
- Step 3, from echo to velocity: once the mean over the 8 frames is removed, the blood
  echo slides a little deeper every frame. That slide, and nothing else, is the Doppler
  measurement.
- Step 4: with the whole probe listening, the map shows one component only. Five
  listening groups give five projections, and the three components come out of a small
  least-squares fit.
- Step 5, the ladder figure: follow the profile across the vessel from design 1 to 7. It
  fills in, gets less noisy, and the arrows outside the vessel thin out from design 3 on.
- Step 5, numbers figure, panel C: in most designs the error is largest in the shallow
  third of the tube (design 7: about 22 % shallow, 9 % middle, 13 % deep).
- Try it: in `settings.py`, switch `MACHINE` to `"desktop"` (more scatterers, finer caps
  and voxels) and compare the step 5 numbers with the laptop ones.

## Laptop or desktop: `settings.py`

Every size knob lives in `settings.py`; change `MACHINE = "laptop"` to `"desktop"` for the
realistic run (10× the scatterers, finer caps and voxels). Each machine writes to its own
`out/<MACHINE>/` folder, and the RF checkpoints refuse data made with other settings. The
checkpoint does not track the impulse responses: delete `out/` after changing the pulse.

## Sources

- Haidour et al., *Multi-lens ultrasound arrays enable large scale three-dimensional
  micro-vascularization characterization over whole organs*, Nature Communications 16
  (2025).
  [doi:10.1038/s41467-025-64911-z](https://doi.org/10.1038/s41467-025-64911-z)
- Kasai, Namekawa, Koyano, Omoto, *Real-time two-dimensional blood flow imaging using an
  autocorrelation technique*, IEEE Trans. Sonics Ultrason. 32(3), 458–464 (1985).
  [doi:10.1109/T-SU.1985.31615](https://doi.org/10.1109/T-SU.1985.31615)
- Loupas, Powers, Gill, *An axial velocity estimator for ultrasound blood flow imaging,
  based on a full evaluation of the Doppler equation by means of a two-dimensional
  autocorrelation approach*, IEEE TUFFC 42(4), 672–688 (1995).
  [doi:10.1109/58.393110](https://doi.org/10.1109/58.393110)
- Yiu & Yu, *Least-squares multi-angle Doppler estimators for plane-wave vector flow
  imaging*, IEEE TUFFC 63(11), 1733–1744 (2016).
  [doi:10.1109/TUFFC.2016.2582514](https://doi.org/10.1109/TUFFC.2016.2582514)
- Tiran et al., *Multiplane wave imaging increases signal-to-noise ratio in ultrafast
  ultrasound imaging*, Phys. Med. Biol. 60(21), 8549–8566 (2015).
  [doi:10.1088/0031-9155/60/21/8549](https://doi.org/10.1088/0031-9155/60/21/8549)
