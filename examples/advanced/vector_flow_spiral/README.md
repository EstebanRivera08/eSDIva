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

![grid vs spiral](expected/spiral_vs_grid.png)

## The idea

Doppler measures how fast the round trip shortens, so one transmit–receive pair measures
one projection of the velocity:

```
v_measured = v · (a_tx + a_rx) / 2
```

Three or more pairs looking from different angles give the full vector, by a per-voxel
least-squares fit.

## Concepts, question by question

**How is a frame built?**
- One frame = N emissions (here 4), each firing one central cap.
- Emissions run at the emission PRF; frames run N times slower. The frame rate is the
  Doppler PRF, so N sets the aliasing limit.
- The blood moves before every emission, not only between frames.
- For each receive group, the N emissions of a frame are beamformed and summed coherently
  into one volume.
- The frames stack into a slow-time signal per voxel: the Doppler packet (8 frames).
- Clutter filter, then the Kasai autocorrelation estimator: one velocity projection per
  transmit–receive pair.

**Which Doppler estimator, and where does it come from?**
- Kasai's autocorrelation estimator (Kasai et al., IEEE Trans. Sonics Ultrason. 1985),
  the one inside every colour-Doppler scanner.
- Between two consecutive frames a scatterer moving at v along the projection shortens
  the round trip by 2v/PRF, so its echo phase turns by 4π f v / (c PRF).
- Multiply each frame by the conjugate of the previous one and sum over the packet:
  the angle of that sum is the mean phase turn per frame, hence v. Strong echoes weigh
  more, which keeps the estimate stable in speckle.
- Past the Nyquist velocity c PRF / (4f) the turn exceeds half a cycle and wraps:
  aliasing.

**Which clutter filter, and why not SVD?**
- The tissue echo is 10–60 dB above blood and must go first. Still tissue returns the
  same echo in every frame of the packet; blood does not.
- *Mean subtraction* removes the slow-time mean of each voxel: a fixed high-pass
  filter with a cutoff near PRF / (2N).
- *SVD* (Demené et al., IEEE TMI 2015) stacks the packet as a frames × voxels matrix and
  removes its strongest singular components: the echo shared by many voxels with the
  same slow-time pattern, i.e. tissue, even when it moves. It is the standard for
  ultrafast Doppler, where packets hold hundreds of frames and the tissue moves.
- Here the packet is 8 frames and the tissue is perfectly still, so its first singular
  component is the slow-time mean: SVD should remove about the same thing. Step 8
  checks this, and the tissue-free phantom shows what a perfect filter would give.

**What do the error numbers mean?**
- Each estimate is compared with the true velocity in the vessel core (true speed above
  half the peak), in % of the 0.5 m/s peak speed.
- *Random error* (SD): spread of the estimate around its own mean, from speckle and
  noise. A longer packet or more angles average it down.
- *Systematic error* (bias): the length of the mean error vector, measured minus true.
  An offset that averaging does not remove: a flattened profile, a direction tilt.
- *Precision* and *recall* score the arrows shown: precision is the share of shown
  arrows that sit on real flow, recall the share of the vessel that shows an arrow.

**Why one cap per emission, and not a plane wave?**
- The caps are diverging lenses: one cap is a point-like source behind the probe. One
  firing lights the whole vessel, and the source position (so `a_tx`) is known exactly.
- The lens does not spoil a plane wave. It makes each cap point-like, which helps to build
  a wavefront out of many caps.
- What limits a plane wave here: the sparse pitch (several λ) gives grating lobes, which
  the spiral spreads into clutter. And each cap's narrow beam caps the steering angle.
- The trade-off is energy: a plane wave fires every cap, one cap fires one. When receiver
  noise dominates the error, single-cap emissions pay for it.

**Why split the receive aperture?**
- Velocity needs angle diversity. The central caps sit close together, so the transmits
  hardly tilt `a_tx`; the angles must come from receive.
- Receive groups (centre + four petals) add angles without extra emissions, so the PRF is
  kept. The price: each projection uses fewer caps, so it has less SNR and a wider PSF.
- Steered transmits (tilted plane waves, sources spread over the aperture) are the other
  route: they add angles but spend emissions.

**Why is the error not the same everywhere?**
- A cap only hears points inside its beam cone. The petals are fixed on the probe, so a
  point far off the probe axis can fall outside a whole petal's cone. That projection is
  then mostly noise, yet the fit weighs it like the others.
- The projection direction uses the petal's centroid. The caps that really hear the point
  have another centroid, so the assumed angle is wrong there.
- Points further off-axis also get less transmit energy. The fixed petals and the narrow
  cap beams make accuracy depend on position. This is a property of the probe and the
  beamformer, not of the phantom.

**How should the results be read?**
- The vessel-core error says how well the flow is measured inside the vessel. It does not
  count arrows that appear outside it (false positives).
- The end-on lumen view averages the tube along its length. It shows the profile shape
  but hides how the error changes along the tube.

## The pipeline, step by step

**Acquisition (simulated RF, the slow part)**
1. Probe: 252 diverging caps on a golden-angle spiral; each cap is a point-like source
   behind the probe (its virtual source).
2. Phantom: a tilted vessel with Poiseuille blood plus still tissue. The blood moves
   before every emission, so each emission gets its own scatterer cloud.
3. Sequence: a frame is one emission per firing cap (or one Hadamard-coded emission per
   row); 8 frames make the Doppler packet. Every cap records every emission.
4. RF: `sequence_rf` simulates each emission and checkpoints it to `out/<MACHINE>/`.

**Processing (beamforming only, fast to redo)**
5. Receiver noise (noisy runs): white noise on every channel, one level for every
   design, set so blood stands 20 dB above it in the step-4 image. Coded RF is decoded
   back to one cap per emission after the noise.
6. Beamforming: for each firing cap and each receive group (centre + four petals),
   delay-and-sum every frame into a volume, listening from the caps' virtual sources.
7. IQ + clutter filter: demodulate at the measured echo frequency, subtract the
   slow-time mean (removes still tissue, and slow flow with it).
8. Doppler: the Kasai autocorrelation estimator gives one velocity projection per
   (transmit, receive) pair and voxel, along `(a_tx + a_rx)/2`, plus its flow power.
9. Vector fit: per voxel, least squares of all projections, each weighted by its flow
   power; the residual says how well the projections agree.
10. Display: vectors pooled over 2 mm blocks by trust (power / residual), kept above a
    trust threshold and below the aliasing limit.
11. Score: per third of the tube, lateral and axial SD, bias and direction error in the
    vessel core; precision and recall of the shown arrows over the whole volume.

## Run it

| Step | What it does |
|---|---|
| `step1_spiral_probe.py` | Builds the spiral and shows one point target imaged by the grid and by the spiral |
| `step2_flow_phantom.py` | Builds a tilted 3-D vessel with Poiseuille flow plus static tissue, one scatterer cloud per emission |
| `step3_acquire_rf.py` | Estimates the runtime on your machine, then runs a checkpointed `sequence_rf` into `out/<MACHINE>/` |
| `step4_vector_flow.py` | Beamforms each sub-aperture, runs Doppler, solves for the 3-D vector, and compares it with the truth |
| `step5_design_the_transmit.py` | Lesson, part 1: the insonification on paper (time budget, projection geometry, cap beam). Seconds |
| `step6_compare_transmits.py` | Lesson, part 2: simulates six designs without noise and with receiver noise, and checks step 5 |
| `step7_receive_and_estimator.py` | Transmit ring sweep (+ controls) × three receive schemes × two fits, scored shallow / middle / deep plus detection |
| `step8_velocity_window.py` | The measurable speed window, and the levers that move it: frame rate, clutter filter (mean vs SVD), Hadamard coding |
| `step9_hypothesis_tests.py` | Tests each explanation of the errors: noise vs misplaced echo, floor vs blur, blur vs scale error (plug flow), projection directions |
| `step11_more_caps_per_frame.py` | 16 caps per frame (Hadamard), grouped afterwards; why caps cannot be fired together as one source; Hadamard-motion control |
| `step12_overlapping_receive.py` | More receive petals after summing caps: overlapping 90° sectors vs a disjoint control |
| `step13_longer_packet.py` | 16-frame Doppler packet: are the remaining errors speckle (time looks help) or angles? |
| `step14_why_longer_packet_less_bias.py` | Why 16 frames lower the systematic error: averaging before vs after Kasai's arg, plug flow, noise |
| `step10_strategies.py` | Other vector strategies on the same RF (summed transmits, image-measured directions, speckle tracking) and which arrows to show |

```bash
uv run examples/advanced/vector_flow_spiral/step1_spiral_probe.py
uv run examples/advanced/vector_flow_spiral/step2_flow_phantom.py
uv run examples/advanced/vector_flow_spiral/step3_acquire_rf.py
uv run examples/advanced/vector_flow_spiral/step4_vector_flow.py
uv run examples/advanced/vector_flow_spiral/step5_design_the_transmit.py
uv run examples/advanced/vector_flow_spiral/step6_compare_transmits.py   # ~15 min on a laptop
uv run examples/advanced/vector_flow_spiral/step7_receive_and_estimator.py
uv run examples/advanced/vector_flow_spiral/step8_velocity_window.py
uv run examples/advanced/vector_flow_spiral/step9_hypothesis_tests.py   # one new RF (plug flow)
uv run examples/advanced/vector_flow_spiral/step10_strategies.py        # processing only
uv run examples/advanced/vector_flow_spiral/step11_more_caps_per_frame.py  # two new RFs
uv run examples/advanced/vector_flow_spiral/step12_overlapping_receive.py  # processing only
uv run examples/advanced/vector_flow_spiral/step13_longer_packet.py        # one new RF, 16 frames
uv run examples/advanced/vector_flow_spiral/step14_why_longer_packet_less_bias.py  # one new RF (plug)
```

## Lesson: transmit and receive together, and the fit (step 7)

**Why test them together?**
- A projection points along `(a_tx + a_rx)/2`: transmit and receive share the angle
  diversity. A receive scheme judged under one transmit layout is only half an answer.
- Transmit layouts, each cap fired on its own: 4 central caps (almost one source,
  angles from receive only), and the centre cap + 4 caps on a ring swept out to the
  edge of the cap beam at the vessel depth. Wider rings tilt `a_tx` more, but the vessel
  sits further out in each ring cap's beam, so less energy reaches it.
- 5 central caps is the control: the rings fire 5 caps per frame, so it separates
  "more emissions" from "more angle".
- This is the full-simulation version of the step-5 paper sweep, which looks at one
  point only and ignores receive directivity, resolution and speckle correlation.
- Receive and fit are beamforming only: a new layout costs one simulation, a new
  receive scheme none.

**Which receive apertures?**
- *Petals* (centre + four outer regions) fixed on the probe. With every cap summed, the
  viewing angle changes with the voxel and a far voxel may lie outside a petal's beam.
- *A narrower receive cone* (the cap beam's -6 dB edge) keeps, per voxel, only the caps
  that hear it well. Trade: fewer deaf caps adding noise, but fewer caps adding signal
  and averaging speckle. Caps past the -6 dB edge still hear, so the cone can cost more
  than it saves.
- *Around the source*: one disc centred on the firing cap. It looks from where the wave
  came from, so only spread transmits give it angles.

**Which fit?**
- *Least squares*: every projection that hears the voxel counts equally.
- *Power-weighted*: each projection counts by its flow power, a proxy for its SNR.
  Flow power also includes noise, so at low SNR the weights flatten.

**How is it scored?**
- Accuracy per third of the tube (shallow, middle, deep), so an error that depends on
  position shows instead of averaging out.
- Detection over the whole volume: *precision* (are the shown arrows real flow?) and
  *recall* (is the whole vessel shown?). Core accuracy alone ignores false flow outside
  the vessel and missing flow inside it.
- One phantom: a difference smaller than the spread between phantoms is not a finding.

## Lesson: choosing the insonification

Step 4 fired the 4 central caps and compounded them. Was that a good choice? Three
questions decide it, and step 5 answers each on paper before anything is simulated.

**1. How many transmits per frame?** Every emission waits for the deepest echo
(`PRF_max = c / 2 z_max` ≈ 11 kHz at 70 mm, so 10 kHz here). N transmits per frame share
that rate:

| N | Doppler PRF | aliasing limit | 8-frame packet | peak phase per frame |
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
off the optimum from this model. The model looks at one point and ignores receive
directivity, resolution and speckle correlation, so it gives the trend; step 7 checks
the radius in the full simulation.

![ring radius sweep](expected/ring_radius_sweep.png)

**3. How are they fired?**
- *Compounded*: summed into one image, √n more SNR, but one direction.
- *One by one*: n directions, each at single-cap SNR.
- *Hadamard-coded*: every cap fires at every emission with ±1 drive signs (one row of a
  Hadamard matrix per emission), and the n single-cap images are decoded afterwards. That
  gives n directions **and** √n more SNR, provided the blood barely moves during the n
  emissions.

## Lesson: the velocity window (step 8)

**Which speeds can a sequence measure?**
- Doppler reads each projection from the phase turned between frames, so only projected
  speeds inside a window are measured.
- Top: the Nyquist velocity `v_N = c·PRF_d / (4 f)`. Faster projections alias: they
  wrap and flip sign.
- Bottom: the clutter-filter cutoff. Subtracting the slow-time mean of N frames removes
  Doppler shifts slower than about PRF_d / (2N), so slow projections go with the tissue.
- The window's width (top / bottom) is set by N alone; the Doppler PRF only slides it.
  A longer packet widens it, a lower PRF moves it down.
- A tilted vessel projects only part of its speed on each direction: here the
  projections spread over roughly a decade, from wall flow to the axis. The window has
  to hold that whole spread, not just the peak speed.

**Which levers move it?**
- *Frame rate* (more emissions per frame, or idle slots): slides the window down. Slow
  projections leave the clutter-filter cutoff, and the same speed turns more phase per frame.
  Costs aliasing headroom.
- *Clutter filter*: SVD instead of mean subtraction (processing only), against the
  tissue-free phantom with no filter (the ideal).
- *Packet size*: widens the window and averages more; costs acquisition time.
- *Energy* (Hadamard coding): √n more SNR at the same frame rate. Pays only while
  receiver noise limits; it does not touch the window.
- Each lever is tested against a control that isolates it: 4 central caps with an idle
  slot (frame rate without the extra emission), the same phantom without tissue and
  without wall filter (an ideal clutter filter), and coded vs one-by-one firing of the
  same caps.

![velocity window and levers](expected/velocity_window.png)
![lowest-error design along and across the vessel](expected/slices_velocity_window_best.png)

## What the simulations say (one phantom, laptop settings)

The ranking below is a characterization: one phantom cannot separate effects smaller
than the spread between phantoms.

- **The window is badly placed.** About half of the projections in the vessel core sit
  below the clutter-filter cutoff, while the aliasing limit is several times above the
  fastest projection. The ideal clutter filter cuts the velocity noise of the central
  design by about a third, and most of the shallow-end excess goes with it.
- **The frame rate, not the extra cap, explains most of the "5 caps beat 4" effect.**
  An idle slot alone recovers about two thirds of the gain.
- **Spreading the transmits helps, up to about ½–¾ of the cap cone.** Wider rings tilt
  `a_tx` more, but at the cone edge the energy reaching the vessel drops and both
  accuracy and detection fall.
- **Receive: keep every cap, weight by power.** Narrowing the receive cone to the cap
  beam's -6 dB edge always costs (caps beyond it still hear); receiving around the source
  needs spread transmits and still loses to the petals. Power-weighting the fit halves
  the error once receiver noise matters.
- **SVD does not beat mean subtraction here.** One-component SVD gives the same or a
  slightly larger error (1–3 % of peak) in every design. Expected: the tissue is
  perfectly still and the packet holds 8 frames, so the strongest singular component
  is the slow-time mean itself. SVD earns its place with moving tissue and long
  packets; this phantom has neither, so it cannot show that gain.
- **Hadamard coding pays where receiver noise limits** (4 spread caps), and adds nothing
  once the design is limited by speckle and the clutter filter (8 caps on two rings).
- **Best so far: 8 caps on two rings (½ and ¾ cone).** More angles, more
  speckle looks, and a frame rate that pulls the window down. Its aliasing limit still
  allows a peak flow of about 1 m/s on this vessel.
- **A systematic error of 20–30 % of peak remains in every design**, with the ideal
  clutter filter too, and it does not shrink with more angles or less noise. The profile
  comes out flattened, the centre at about 60 % of the true peak. Step 9 tests why: it
  is mostly not blur (see below).

**What to try next, from these findings**
1. Fit the window to the flow: choose the frames per packet and the emissions per
   frame so the slowest projection worth measuring clears the clutter-filter cutoff and the
   fastest stays under `v_N`.
2. Tissue motion in the phantom (breathing-like drift), the case where SVD should pull
   ahead of mean subtraction.
3. Then more phantoms, to turn this ranking into findings.

## Lesson: why arrows outside the vessel, and other strategies (steps 9–10)

Each explanation was tested with a run that could prove it wrong (lowest-error design
of step 8, one phantom).

**Are the arrows outside the vessel noise?** No. Without any receiver noise, 80 % of
the shown arrows are off the vessel (precision 20 %), spread up to 12 mm from the wall.
They are real blood echo shown in the wrong place.

**Blur near the wall, or a floor far away?** A floor. Imaged out into a margin that
holds no scatterer at all, the flow power falls within about 1.5 mm of the wall (the
main lobe), then stays flat at −11 to −13 dB out to 15 mm. That is the sparse spiral's
diffuse floor: each flowing point leaks about 1/N of its power everywhere, and a
vessel is thousands of flowing points, so the leaks add up. A trust gate at 5 % of the
best block (−13 dB) passes it. The floor carries velocity too (0.15–0.27 m/s outside
the wall). Summing the 8 transmit caps coherently lowers it by 6–8 dB: the transmit
side of a spread aperture suppresses the floor as well (two-way floor).

**Flattened profile: blur or scale error?** Mostly a scale error. With plug flow (the
same scatterers, all at the peak speed) the centre still reads 69 %, where blur would
leave it near 100 %.

**Where does the scale error come from?** The projection directions. A projection
reads the velocity along the image's local spatial frequency k (the phase advances by
k · dr when the blood moves dr). The geometry, (a_tx + a_rx)/2, overestimates its
lateral part by up to 40 % on the outer petals: the caps' directivity, the pulse
spectrum and the beamformer reshape the image. Measuring k in each projection's own
image (the phase step between neighbouring voxels, the spatial counterpart of the Kasai
estimator; Loupas et al. 1995 do this along depth) raises the plug centre to 79 %.
The mean clutter filter is not the cause: on 8 frames it pushes slow phases *up*.

**Which arrows to show?** Swept from lenient to strict, flow power alone is the best
gate (about 88 % precision at 80 % recall). Kasai coherence and the agreement between
projections, or between two halves of the aperture, are near chance: the leaked echo
is real, coherent blood, and both halves of the aperture see it alike.

| Strategy (with noise) | random error | systematic error | centre | precision | recall |
|---|---|---|---|---|---|
| Doppler, 40 projections (step 8 best) | 13 % | 29 % | 63 % | 33 % | 95 % |
| same, image directions | 14 % | 26 % | 70 % | 39 % | 93 % |
| Doppler, 8 caps summed, 5 projections | 26 % | 26 % | 64 % | 86 % | 87 % |
| same, image directions | 28 % | 18 % | 86 % | 87 % | 84 % |
| caps summed in pairs (20 projections), image directions | 16 % | 23 % | 74 % | 75 % | 88 % |
| caps summed in fours (10 projections), image directions | 21 % | 21 % | 79 % | 78 % | 88 % |
| speckle tracking + Kasai, full aperture | 27 % | 24 % | 78 % | 97 % | 19 % |

Errors in % of the 0.5 m/s peak over the vessel core; centre = measured / true speed
within 1.5 mm of the axis. Summing the transmits before the petals fixes detection;
image directions fix most of the scale; together they halve the systematic error and
keep 87 % precision, at the price of twice the random error (5 projections instead of
40). Grouping the caps traces the trade-off between those ends: the more caps summed,
the lower the floor and the systematic error, and the fewer projections, so the higher
the random error. Pairs give the lowest total error (16 % random, 23 % systematic).
Speckle tracking uses the full aperture (finest cell) but loses most of the
vessel at the default gate and still under-reads.

![testing the hypotheses](expected/hypothesis_tests.png)
![the same RF with and without noise](expected/noise_vs_no_noise_3d.png)
![strategies and gates](expected/strategies.png)
![lowest-error strategy along and across the vessel](expected/slices_strategies_best.png)
![fewest false arrows: 8 caps summed, image directions](expected/slices_strategies_cleanest.png)
![the same in 3-D](expected/flow_3d_strategies_cleanest.png)

**Open, with the test that would answer it:**
- The plug centre still reads 79 %, not 100 %: floor leakage mixing phases from the
  rest of the vessel, or k measured too coarsely on 1 mm voxels? Test: a shorter vessel
  (less flowing volume, less floor) and a finer lateral grid.
- Speckle tracking under-reads (lateral speed ratio about 0.73): sub-voxel peak bias, or
  the velocity gradient inside the 2 mm block? Test: an interpolated correlation peak
  and a finer grid.

## Lesson: more caps per frame (step 11)

**Can several caps fire at once as one source?** No. Neighbouring caps are 3.6
wavelengths apart, so a group fired together is a sparse transmitter: its wavefronts
come from different centres, and delays line them up along one direction only.
*Test:* a point at 50 mm images at 49.95 mm with one cap, at 51.95 mm (and doubled)
with a delayed pair, and nowhere in 40–60 mm with a delayed four. Each cap must be
decoded on its own, so more caps per frame means more emissions per frame.

**16 caps, Hadamard over 16 emissions, grouped afterwards** (with noise):

| | random error | systematic error | centre | precision | recall |
|---|---|---|---|---|---|
| 8 caps, one by one (40 projections) | 14 % | 26 % | 70 % | 39 % | 93 % |
| 8 caps, all summed (5) | 28 % | 18 % | 86 % | 87 % | 84 % |
| 16 caps, one by one (80) | 12 % | 30 % | 64 % | 25 % | 98 % |
| 16 caps, in pairs (40) | 12 % | 28 % | 67 % | 54 % | 98 % |
| 16 caps, in fours (20) | 14 % | 25 % | 70 % | 73 % | 98 % |
| 16 caps, all summed (5) | 22 % | 17 % | 80 % | 82 % | 96 % |

Twice the caps lowers the random error at every grouping and shows more of the vessel
(recall 95–98 %). The frame is twice as long, so the Nyquist velocity halves to
0.35 m/s, but only 1 % of the core projections exceed it. The extra systematic error
of the one-by-one case is partly the Hadamard decoding, which assumes the blood stands
still over the 16 coded emissions (1.6 ms, 0.8 mm, about λ/2). *Control:* the same caps
fired uncoded, without noise: 30 → 27 % one by one, no change (17 vs 18 %) when all
are summed. The trade-off between floor and projections remains; 16 caps all summed
ties the best total error so far (22 % + 17 %) with the best recall.

![more caps per frame](expected/more_caps_per_frame.png)

## Lesson: overlapping receive petals (step 12)

Summing the caps leaves few projections; can receive give them back? Same 16-cap RF,
the outer ring split into more petals (with noise):

| 16 caps, all summed | projections | random error | systematic error | precision | recall |
|---|---|---|---|---|---|
| centre + 4 quadrants | 5 | 22 % | 17 % | 82 % | 96 % |
| centre + 8 overlapping 90° sectors | 9 | 18 % | 17 % | 81 % | 97 % |
| centre + 16 overlapping 90° sectors | 17 | 18 % | 18 % | 77 % | 98 % |
| centre + 8 disjoint 45° sectors (control) | 9 | 17 % | 19 % | 83 % | 93 % |

Eight receive directions lower the random error from 22 to 18 %; sixteen give nothing
more, where independent projections would reach about 12 %. The disjoint control, with
half-size petals, gives the same random error, so the overlap is not what limits it:
past about eight directions, the projections stop carrying new information (with caps
grouped in fours: 14 → 12 % from 20 to 36 projections, then flat at 68). Hypothesis for
why: the projections all share the same blood scatterers and differ only by receive
angle, so their speckle errors stay correlated; the remaining random error would then
be set by the speckle of each resolution cell, which only more frames or more
independent looks (transmit angles, compounding over time) reduce. Step 13 tests it.

![overlapping receive petals](expected/overlapping_receive.png)
![step 12 best along and across the vessel](expected/slices_overlapping_best.png)

## Lesson: a longer Doppler packet (step 13)

If the step-12 plateau is speckle, new looks in time should break it where new angles
did not: over a longer packet the blood moves on (0.8 mm per frame at the peak) and new
scatterers fill each cell. Same 16 caps, 16 frames instead of 8; the phantom is
deterministic, so frames 1–8 are the step-12 acquisition (and reproduce its numbers).
With noise, 16 caps all summed:

| Receive | packet | random error | systematic error | centre | precision | recall |
|---|---|---|---|---|---|---|
| centre + 4 quadrants | frames 1–8 | 22 % | 17 % | 80 % | 82 % | 96 % |
| centre + 4 quadrants | frames 9–16 (control) | 22 % | 16 % | 83 % | 85 % | 95 % |
| centre + 4 quadrants | 16 frames | 14 % | 14 % | 84 % | 75 % | 100 % |
| centre + 8 overlapping 90° | frames 1–8 | 18 % | 17 % | 80 % | 81 % | 97 % |
| centre + 8 overlapping 90° | frames 9–16 (control) | 18 % | 16 % | 82 % | 84 % | 95 % |
| centre + 8 overlapping 90° | 16 frames | 13 % | 14 % | 83 % | 73 % | 100 % |
| centre + 4 quadrants | 16 frames, 8-frame cutoff | 15 % | 14 % | 84 % | 80 % | 99 % |
| centre + 8 overlapping 90° | 16 frames, 8-frame cutoff | 13 % | 14 % | 83 % | 79 % | 99 % |

"8-frame cutoff": the slow-time mean of each 8-frame half is removed on its own, which
keeps the clutter-filter cutoff of an 8-frame packet (0.056 PRF at half power, against
0.028 PRF for the mean of 16 frames) while Kasai averages R(1) over all 16 frames.

- **Time looks do what angles could not.** Doubling the packet lowers the random error
  by 1.4–1.6× (prediction for independent speckle: √2 = 1.41), while doubling the
  receive angles had stopped helping. The control (frames 9–16 alone) gives the same
  error as frames 1–8, so the gain comes from combining the two, not from a better
  second half. This supports the step-12 hypothesis: the remaining random error is
  the speckle of each resolution cell, shared by all receive angles.
- With caps in fours the gain is smaller (14 → 11 %, 12 → 10 %): that design was
  already closer to a floor that time does not average out.
- **Systematic error drops 17 → 14 %, and not because of the cutoff.** 16 frames halve
  the mean filter's cutoff (about PRF / 2N), the obvious suspect, but with the 8-frame
  cutoff kept the systematic error is still 14 %. The drop comes from the longer
  packet itself; why is not tested here.
- **Precision drops 82 → 73–75 % with the 16-frame cutoff, and the cutoff is most of
  it.** With the 8-frame cutoff it comes back to 79–80 % (81–82 % at 8 frames), with
  99 % recall and the same random and systematic errors: the lower cutoff passed slow
  echoes outside the vessel (that they are the floor leakage, whose phase turns slowly,
  is a hypothesis). The remaining 2 points are untested.
- The cost is time: the packet doubles to 25.6 ms (625 Hz Doppler PRF), so the
  volume rate of velocity estimates halves.

Best total error so far: 16 caps per frame, all summed, centre + 8 overlapping
receive petals, 16-frame packet with the 8-frame cutoff: 13 % random, 14 % systematic,
centre at 83 %, 79 % precision, 99 % recall. Against 8 frames, it trades half the
volume rate for 5 points less random error and 3 less systematic, at the same precision.

![longer packet](expected/longer_packet.png)
![best so far along and across the vessel](expected/slices_longer_packet_best.png)

## Lesson: why a longer packet lowers the systematic error (step 14)

Step 13 left one gain unexplained: 16 frames lower the systematic error 17 → 14 %
even with the 8-frame clutter cutoff. Two tests on the same design (16 caps all summed,
8 overlapping petals, 8-frame cutoff), each with and without receiver noise:

- **where the frames are combined**: A, Kasai on all 16 frames (frame-pair products
  summed, then one arg); B, Kasai on each 8-frame half, the two velocity maps averaged;
- **which flow**: parabolic, and plug flow (no speed gradient inside a resolution cell).

| Flow | frames 1–8 | frames 9–16 | B: two 8-frame maps averaged | A: Kasai on 16 frames |
|---|---|---|---|---|
| parabolic | 17.2 % | 15.8 % | 16.5 % | 14.3 % |
| plug | 14.1 % | 13.2 % | 13.7 % | 10.2 % |

(systematic error, noise-free; with noise every number is within 0.1 point)

- **Averaging maps does nothing; summing before the arg does.** B is just the mean of
  the two halves; A beats it by 2.2 points (parabolic) and 3.5 (plug). So the bias
  lives in the non-linear step: the arg of a short sum of frame-pair products is
  biased, and pooling more frames before taking it removes part of that bias.
  Averaging velocities afterwards cannot.
- **Not receiver noise** (identical with and without), **not the speed gradient
  inside a cell** (plug flow gains as much or more).
- **Not the on-axis speed either**: with plug flow the centre speed stays at 90–91 %
  while the systematic error falls 3.5 points, so the gain is mostly in direction.
- Two things are pooled over frames in A: R(1), and the phase step between voxels that
  measures each projection's direction k. Which one carries the gain is untested
  (test: k from 16 frames with R(1) from each half, and the reverse).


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
| `N_BLOOD`, `N_TISSUE` | 2 500 / 1 500 | 25 000 / 15 000 | about 10 scatterers per resolution cell: real speckle |
| `PACKET` | 8 | 8 | same sequence on both: the desktop changes fidelity, not the experiment |
| `VOXEL_MM` | 1 mm | 0.5 mm | finer vectors (beamforming costs 4×) |
| `PHANTOM_SEEDS` | 1 phantom | 1 phantom | add seeds for the spread between realizations (needed to turn the ranking above into findings) |

The laptop run takes about half an hour; step 3 prints its own estimate for your
machine before starting. Each machine writes to its own `out/<MACHINE>/` folder. The RF
checkpoints refuse data from other settings, and step 6 recomputes its results whenever
the settings change, so a desktop run never reuses laptop numbers. The RF checkpoint
does not track the impulse responses, so delete `out/` after changing the pulse.
