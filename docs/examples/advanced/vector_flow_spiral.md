---
icon: lucide/move-3d
---

# Advanced: 3-D Vector Flow with a Spiral Probe

Doppler on its own measures only one component of the blood velocity. This study recovers
the **full 3-D vector** with a sparse matrix probe. It uses the 252 optimized diverging caps of
Haidour et al. (*Nature Communications*, 2025, see [Multilens Element Fit](multilens_element_fit.md)),
placed on a **golden-angle spiral** instead of the paper's 18 × 14 grid.

## What you will learn

- **Why a spiral**: the same caps over the same area, but no repeated spacing, so the grating
  lobes of a 3.6 λ pitch smear into a diffuse floor
- **Diverging-wave compounding from single caps**, each beamformed from its virtual source
  behind the surface
- **A moving 3-D phantom**: positions given as `(N_emissions, N_scat, 3)`, one cloud per
  emission, with a Poiseuille vessel tilted in all three axes
- **Multi-aperture vector Doppler**: each receive group measures `v · (a_tx + a_rx) / 2`, and
  five groups give five projections, which a least-squares fit turns into (vx, vy, vz)

## Grid vs spiral

![grid vs spiral](../expected/advanced/vector_flow_spiral/spiral_vs_grid.png)

The same point target is imaged by both arrays, each with four diverging-wave transmits. The
grid repeats its phase pattern and throws four-fold ghost copies. The spiral spreads the same
energy into a low, irregular floor.

## The estimated flow

![3-D vectors](../expected/advanced/vector_flow_spiral/flow_3d.png)
![3-D vectors with the probe](../expected/advanced/vector_flow_spiral/flow_3d_with_probe.png)

## Run it

```bash
uv run examples/advanced/vector_flow_spiral/step1_spiral_probe.py   # grid vs spiral
uv run examples/advanced/vector_flow_spiral/step2_flow_phantom.py   # 3-D preview
uv run examples/advanced/vector_flow_spiral/step3_acquire_rf.py     # the long one
uv run examples/advanced/vector_flow_spiral/step4_vector_flow.py    # vectors vs truth
uv run examples/advanced/vector_flow_spiral/step5_design_the_transmit.py  # lesson: on paper
uv run examples/advanced/vector_flow_spiral/step6_compare_transmits.py    # lesson: simulated
uv run examples/advanced/vector_flow_spiral/step7_receive_and_estimator.py  # transmit x receive x fit
uv run examples/advanced/vector_flow_spiral/step8_velocity_window.py       # speed window, levers
uv run examples/advanced/vector_flow_spiral/step9_hypothesis_tests.py     # test each explanation
uv run examples/advanced/vector_flow_spiral/step10_strategies.py          # other strategies, gates
uv run examples/advanced/vector_flow_spiral/step11_more_caps_per_frame.py  # 16 caps per frame
uv run examples/advanced/vector_flow_spiral/step12_overlapping_receive.py  # more receive petals
uv run examples/advanced/vector_flow_spiral/step13_longer_packet.py        # 16-frame packet
uv run examples/advanced/vector_flow_spiral/step14_why_longer_packet_less_bias.py  # why
```

## Lesson: transmit and receive together, and the fit

A projection points along `(a_tx + a_rx)/2`, so transmit and receive share the angle
diversity and step 7 tests them together. Transmit layouts, each cap fired on its
own: **4 central caps** (angles from receive only), **5 central caps** (the emission-count
control), and **the centre + 4 caps on a ring** swept out to the cap beam's edge (wider:
`a_tx` tilts more, less energy reaches the vessel). Three receive schemes: **fixed
petals**, **petals within the cap beam's -6 dB cone** (fewer deaf caps adding noise,
but fewer caps adding signal), and **around the source**
(looks from the firing cap, so only spread transmits give it angles). Two fits: **least
squares** and **power-weighted** (each projection counts by its flow power, a proxy for
SNR). The score is split shallow / middle / deep so a position dependence shows, plus
detection: **precision** (shown arrows that are real flow) and **recall** (vessel shown).
Receive and fit are beamforming only; a new layout costs one simulation.

![receive schemes and fits](../expected/advanced/vector_flow_spiral/receive_and_estimator.png)

## Lesson: choosing the insonification

Steps 5 and 6 ask whether the 4 compounded central transmits of step 4 were a good
choice. Step 5 answers three questions on paper, in seconds:

- **How many transmits?** `PRF_doppler = PRF_emission / N` sets the aliasing limit and the
  Doppler packet duration.
- **From where?** Projections point along `(a_tx + a_rx)/2`, and spread sources tilt `a_tx`.
  But each diverging cap only covers about ±33°.
- **Fired how?** Compounded (√n SNR, one direction), one by one (n directions), or
  Hadamard-coded (± drive signs, decoded: n directions **and** √n SNR).

Speckle favours wide rings and receiver noise favours the centre, so the best ring radius
depends on which one dominates. Step 6 measures both on the central design and reads off
the optimum from this paper model, which looks at one point and ignores receive
directivity, resolution and speckle correlation: it gives the trend, step 7 checks it.

![ring radius sweep](../expected/advanced/vector_flow_spiral/ring_radius_sweep.png)
![transmit layouts](../expected/advanced/vector_flow_spiral/transmit_designs.png)

Step 6 simulates the firing modes (compounded, one by one, Hadamard, a longer packet),
without noise and with receiver noise. The noise is the same white noise on every
channel for every design, set so that **the blood stands 20 dB above it in the step-4
image**.

![bias and SD of each design](../expected/advanced/vector_flow_spiral/transmit_comparison.png)

## Lesson: the velocity window

Doppler measures projected speeds only inside a window. Each projection comes from the
Kasai autocorrelation estimator: the mean echo phase turned between consecutive frames,
4π f v / (c PRF). The top of the window is the Nyquist velocity `v_N = c·PRF_d / (4 f)`;
the bottom is the clutter-filter cutoff, about `PRF_d / (2N)` for a packet of N frames,
below which blood goes with the tissue. The packet size N sets the window's width; the
Doppler PRF slides it. A tilted vessel projects only part of its
speed on each direction, so the window must hold a whole spread of projected speeds.
Step 8 isolates each lever with a control: an idle slot per frame (frame rate without
the extra emission), an SVD clutter filter against mean subtraction (processing
only), the same phantom without tissue and without filter (an ideal clutter filter), and Hadamard-coded vs one-by-one firing
of spread caps.

![velocity window and levers](../expected/advanced/vector_flow_spiral/velocity_window.png)
![lowest-error design along and across the vessel](../expected/advanced/vector_flow_spiral/slices_velocity_window_best.png)

On this phantom the window sits too high: about half of the core projections fall below
the clutter-filter cutoff, while the aliasing limit is far above the fastest one. Lowering the
frame rate explains most of the gain of a 5th transmit, spreading the transmits helps up
to about ½–¾ of the cap cone, Hadamard coding pays only where receiver noise limits, an SVD
clutter filter matches mean subtraction (the tissue here is still), and a systematic
error of 20–30 % of peak remains in every design: the profile comes out flattened. One phantom: a characterization, not yet
findings.

!!! note "Laptop or desktop"
    Every size knob lives in `settings.py`. Change one word, `MACHINE = "laptop"` or
    `"desktop"`, to switch between a quick check (about 4 000 scatterers, coarse caps and
    voxels) and the realistic run (40 000 scatterers, finer caps and voxels); both use the
    same 8-frame sequence and one phantom, and `PHANTOM_SEEDS` adds phantoms whose spread
    tells real effects from speckle luck. Each machine writes to
    its own `out/<MACHINE>/` folder, and step 3 times your machine before it starts.

## Why arrows outside the vessel, and other strategies

Step 9 tests each explanation with a run that could prove it wrong. The arrows outside
the vessel are not noise: without noise, 80 % of them are still off the vessel. They are
real blood echo leaking through the sparse spiral's diffuse floor, flat at −11 to −13 dB
out to 15 mm past the wall, which a 5 % trust gate lets through; summing the transmit caps
coherently lowers it by 6–8 dB. The flattened profile is mostly a scale error, not blur:
plug flow still reads 69 % at the centre. Its source is the projection directions:
the geometry overestimates their lateral part by up to 40 %, and measuring each
projection's direction as the local spatial frequency of its own image raises the plug
centre to 79 %.

![testing the hypotheses](../expected/advanced/vector_flow_spiral/hypothesis_tests.png)
![the same RF with and without noise](../expected/advanced/vector_flow_spiral/noise_vs_no_noise_3d.png)

Step 10 compares strategies on the same RF. Flow power is the best gate; Kasai coherence
and projection agreement cannot tell leaked blood from real flow. Summing the 8 transmit
caps before the receive petals, with image-measured directions, halves the systematic
error (18 % of peak, centre at 86 %) and keeps 87 % of the shown arrows on flow, at
twice the random error of 40 separate projections.

![strategies and gates](../expected/advanced/vector_flow_spiral/strategies.png)
![lowest-error strategy along and across the vessel](../expected/advanced/vector_flow_spiral/slices_strategies_best.png)
![fewest false arrows: 8 caps summed, image directions](../expected/advanced/vector_flow_spiral/slices_strategies_cleanest.png)
![the same in 3-D](../expected/advanced/vector_flow_spiral/flow_3d_strategies_cleanest.png)

Step 11 fires 16 caps per frame. Caps cannot be fired together as one delayed source:
3.6 wavelengths apart, they form a sparse transmitter whose wavefronts do not merge (a
point at 50 mm images 2 mm deep with a delayed pair, not at all with a four). Decoded
one by one and grouped afterwards, 16 caps lower the random error at every grouping
and raise recall to 95–98 %; Hadamard decoding over 16 emissions adds a few points of
systematic error because the blood moves about λ/2 meanwhile.

![more caps per frame](../expected/advanced/vector_flow_spiral/more_caps_per_frame.png)

Step 12 splits the receive ring into more petals after summing the caps. Eight
overlapping 90° sectors lower the random error from 22 to 18 %; sixteen add nothing, and
eight disjoint half-size sectors do as well as eight overlapping ones. Past about eight
receive directions the projections stop carrying new information.

![overlapping receive petals](../expected/advanced/vector_flow_spiral/overlapping_receive.png)

Step 13 doubles the Doppler packet to 16 frames. Where more receive angles had stopped
helping, more frames lower the random error by about √2 (22 → 14 %, 18 → 13 %), and a
second 8-frame packet alone does no better than the first: the remaining random error
is speckle, shared by all receive angles, and only new looks in time average it out.
The systematic error also falls (17 → 14 %). The mean filter over 16 frames halves the
clutter cutoff, which lets slow echoes outside the vessel through (precision 81 → 73 %).
A control keeps the 8-frame cutoff by removing the mean of each 8-frame half: precision
comes back to 79 %, while the random and systematic errors stay at 13 and 14 %, so the
cutoff explains the precision loss but not the systematic gain. Best so far: 16 caps
per frame, all summed, 8 overlapping petals, 16 frames with the 8-frame cutoff (13 %
random, 14 % systematic error, 79 % precision, 99 % recall), at half the volume rate.

![longer packet](../expected/advanced/vector_flow_spiral/longer_packet.png)
![best so far along and across the vessel](../expected/advanced/vector_flow_spiral/slices_longer_packet_best.png)

Step 14 asks why 16 frames lower the systematic error. Running Kasai on all 16 frames
gives 14.3 % (plug flow 10.2 %); running it on each 8-frame half and averaging the two
velocity maps gives 16.5 % (13.7 %), just the mean of the halves. The bias sits in the
non-linear arg: pool the frames before taking it, not the velocities after. It is the
same with and without receiver noise and with plug flow, so neither noise nor the speed
gradient inside a cell causes it.
