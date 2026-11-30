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
```

## Lesson: choosing the insonification

Steps 5 and 6 ask whether the 4 compounded central transmits of step 4 were a good
choice. Step 5 answers three questions on paper, in seconds:

- **How many transmits?** `PRF_doppler = PRF_emission / N` sets the aliasing limit and the
  ensemble duration.
- **From where?** Projections point along `(a_tx + a_rx)/2`, and spread sources tilt `a_tx`.
  But each diverging cap only covers about ±33°.
- **Fired how?** Compounded (√n SNR, one direction), one by one (n directions), or
  Hadamard-coded (± drive signs, decoded: n directions **and** √n SNR).

Speckle favours wide rings and receiver noise favours the centre, so the best ring radius
depends on which one dominates. Step 6 measures both on the central design and reads off
the optimum: 7 mm at 20 dB blood SNR.

![ring radius sweep](../expected/advanced/vector_flow_spiral/ring_radius_sweep.png)
![transmit layouts](../expected/advanced/vector_flow_spiral/transmit_designs.png)

Step 6 simulates six designs, without noise and with receiver noise. The noise is the
same white noise on every channel for every design, set so that **the blood stands 20 dB
above it in the step-4 image**.

![bias and SD of each design](../expected/advanced/vector_flow_spiral/transmit_comparison.png)

Dot = bias, bar = ±1 SD of the per-voxel error over the vessel core, in % of the peak
velocity. The paper model predicted two numbers that the simulation matched. Hadamard
coding brings the lateral SD down to 40 % (simulated 40 %). The best ring gives 65 %
(simulated 64 %). Smaller effects stay hypotheses, each with its test, in the folder
README.

!!! note "Laptop or desktop"
    Every size knob lives in `settings.py`. Change one word, `MACHINE = "laptop"` or
    `"desktop"`, to switch between a quick check (about 3 000 scatterers, an 8-frame
    ensemble, one phantom) and the realistic run (30 000 scatterers, 32 frames, three
    phantoms whose spread tells real effects from speckle luck). Each machine writes to
    its own `out/<MACHINE>/` folder, and step 3 times your machine before it starts.
