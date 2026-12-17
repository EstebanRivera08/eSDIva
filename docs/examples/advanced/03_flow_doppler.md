---
icon: lucide/waves
---

# 3. Ultrafast compound Doppler, replicated against a known truth

[Scripts on GitHub](https://github.com/EstebanRivera08/eSDIva/tree/main/examples/advanced/03_flow_doppler)

Bercoff et al. (2011) showed that colour Doppler built from a few tilted plane waves
matches conventional line-by-line Doppler with far fewer emissions, or buys sensitivity
with a longer packet at the same cost. This study re-runs that claim on a phantom whose
true velocity we set ourselves, which real blood could not give. Six steps, each opening
with a question.

```bash
uv run examples/advanced/03_flow_doppler/step1_define_flow_phantom.py   # the design numbers + 3-D preview
uv run examples/advanced/03_flow_doppler/step2_acquire_RF.py            # the long one
uv run examples/advanced/03_flow_doppler/step3_doppler_processing.py
uv run examples/advanced/03_flow_doppler/step4_visualize.py
uv run examples/advanced/03_flow_doppler/step5_error_budget.py          # simulates one extra control
uv run examples/advanced/03_flow_doppler/step6_videos.py                # the two movies
```

Step 1 is the parameter file the other steps import. The Doppler chain is the one of
Learn 11, from `esdiva.beamforming`: `RF2IQ`, `DAS`, `svd_clutter_filter`,
`echo_center_frequency` and `kasai_velocity`. The whole study runs in about 5 minutes.

**Before you start.** This study builds on IQ (Learn 06), delay-and-sum (Learn 09),
coherent compounding of plane waves (Learn 10) and Doppler with the Kasai estimator
(Learn 11). What it adds: a vessel inside bright tissue, a clutter filter that removes
the tissue, and three ways to spend the same Doppler PRF.

## Step 1: the probe, the vessel and three sequences

**How does the blood move?** As in Learn 11: one scatterer cloud per emission, with the
blood advanced by v/PRF since the previous one, and the tissue still.

```python
positions = np.stack([np.vstack([tissue, blood_at(m)]) for m in range(n_emissions)])
rf, coords = sim.sequence_rf(positions, amplitudes, events, out_path="out/RF_B")
```

**What is compared?** One phantom, probe, pulse, Doppler PRF, estimator and noise level.
Only the transmit changes:

| Sequence | Transmit | Emissions | Slow-time samples |
|---|---|---|---|
| Conventional focused | 72 focused lines, one packet each | 576 | 8 |
| Compounded ultrafast | 9 tilted plane waves per frame | 72 | 8 |
| Compounded, long packet | 9 tilted plane waves per frame | 288 | 32 |

**Why count slow-time samples, not frames?** The estimator sees one number per voxel per
sample, so the fair comparison gives both short sequences 8 samples. What a sample
*costs* is what differs: a conventional sample is one focused emission on one line
(8 × 72 lines = 576 emissions), a compounded sample is one frame of 9 plane waves that
covers the whole box at once (8 × 9 = 72 emissions). Same 8 numbers, 8 times cheaper.

**What limits the angles?** Each emission waits for the deepest echo: `PRF_max = c/(2·z_max)`
= 34.2 kHz at 22.5 mm. Nine angles per frame leave a Doppler PRF of 3.7 kHz, so
v_max = c·PRF/(4·f) = 58 cm/s with the measured echo frequency (2.47 MHz). More angles
would lower it; the vessel's axial peak (22.5 cm/s) stays well under.

**Which probe?** A 3 MHz linear array, 64 elements at half-wavelength pitch, with an
elevation lens focused on the vessel so the slice is thin compared with the 4 mm lumen.
Careful: `elevation_radius_mm` is the lens *radius*; the focus sits one sagitta shallower,
so step 1 asks the probe for `elevation_focus_depth_mm` instead of assuming.

![step 1](../expected/advanced/03_flow_doppler/flow_setup.png)

## Step 2: acquire the RF

Three `sequence_rf` runs, one per sequence, each saved to `out/RF_{A,B,C}/`. Each sequence
moves the blood at *its own* emission rate: the 9 plane waves of a frame fire back to back,
while the conventional sequence fires one whole packet on a line, then the next line. Step 2
first times a few emissions on your machine and tells you how long the run will take.

## Step 3: one estimator for all three

**How is each sequence beamformed?** A focused transmit lights one line, so its echoes go to
that line's column of voxels only. A plane wave lights everything: the 9 angles of one frame
are summed with their phase, and each summed frame is one slow-time sample. Never sum across
frames: that would average away the very phase that carries the flow.

**Then?** The same chain for every sequence (Learn 11): `RF2IQ` on every channel, then
`DAS` gives the packet of beamformed IQ images; the SVD
clutter filter removes the still tissue from the packet of IQ images (one component is
enough here, the tissue does not move; Demené et al. 2015), the echo centre frequency is
measured on that IQ (the depth lag of Loupas et al. 1995), and Kasai gives the velocity. White receiver noise is added first,
the same for all three: without noise, a longer packet would have nothing to average.

Step 3 prints:

| Sequence | Emissions | Vessel mean | Scatter | Detected | Echo centre |
|---|---|---|---|---|---|
| Conventional focused | 576 | 15.32 cm/s | 7.47 cm/s | 76 % | 2.60 MHz |
| Compounded ultrafast | 72 | 16.16 cm/s | 8.30 cm/s | 72 % | 2.47 MHz |
| Compounded, long packet | 288 | 14.58 cm/s | 6.23 cm/s | 85 % | 2.47 MHz |

The true mean over the vessel voxels is 15.44 cm/s. (The image plane cuts the vessel
along a diameter, so the mean is 2/3 of the 22.5 cm/s peak, not the 1/2 of a full
cross-section.)

- **Claim 1 holds.** Ultrafast matches conventional to 0.83 cm/s (5.4 % of the truth) with
  8 times fewer emissions.
- **Claim 2 holds.** The conventional budget spent on a 4 times longer packet cuts the
  scatter from 8.30 to 6.23 cm/s and raises the detected part of the vessel from 72 to 85 %.

Step 3 checks both claims, so the example stops with an error if anything breaks them.

## Step 4: the comparison

![step 4: the three sequences](../expected/advanced/03_flow_doppler/bercoff_arms.png)
![step 4: the trade](../expected/advanced/03_flow_doppler/bercoff_tradeoff.png)

**Why is the profile flatter than the truth?** A Doppler voxel never measures the speed at
one point. Its echo is the sum of every scatterer in the resolution cell, each a little
phasor turning at its own speed; the phase of the sum is roughly their power-weighted mean.
Near the axis the cell also catches slower blood (reads low), near the wall it catches
faster blood (reads high). Step 3 prints it for the long packet: 0.92 × the truth at the
core, 1.43 × at the wall.

## Step 5: where does the remaining error come from?

Each possible cause gets its own control, on the long-packet RF:

| Control (no noise unless said) | Vessel mean / truth |
|---|---|
| Plain mean over the vessel | 0.94 |
| Same, weighted by flow power | 1.04 |
| Plain mean, with 6 dB receiver noise | 0.94 |
| SVD clutter filter, 1 / 2 / 3 components removed | 0.94 / 0.93 / 0.96 |
| **Plug flow** (every blood scatterer at one speed), plain / weighted | 0.99 / 1.00 |

Read it like this. The plug flow has no profile to smooth, and it comes back at 0.99: the
estimator itself is right. With the real parabolic profile, the plain mean reads 6 % low,
and weighting each pixel by its flow power moves it to 4 % high: the weak pixels are the
ones pulling the plain mean down. The number of SVD components removed changes the mean
by 2 % at most, and the noise level used here barely changes it (−0.1 %).

Across the vessel, step 5 prints measured / true speed from the axis to the wall: about
0.9 everywhere inside and 1.42 in the outer fifth for the parabola, flat 0.97–1.02 for
the plug. Only the profile with a gradient gets smoothed.

## Step 6: two movies

Built from what steps 3 and 4 stored, nothing simulated again: the flow you cannot see on
B-mode becoming colour, and the two ways to spend the emission budget.

<video controls muted loop playsinline preload="metadata" style="width:100%;max-width:560px;display:block;margin:0 auto">
  <source src="../../expected/advanced/03_flow_doppler/video1_flow.mp4" type="video/mp4">
</video>

<video controls muted loop playsinline preload="metadata" style="width:100%;max-width:560px;display:block;margin:0 auto">
  <source src="../../expected/advanced/03_flow_doppler/video2_sequences.mp4" type="video/mp4">
</video>

## What you can observe in this example

- In the step 4 figure, the B-mode column is almost the same for all three sequences, and
  the blood is barely visible in it: that is why Doppler exists.
- The two short-packet colour maps look alike, but one cost 576 emissions and the other 72.
  That is the whole point of the paper, and you can see it at a glance.
- The long-packet map is smoother and fills more of the vessel: the extra samples average
  the noise down.
- Look at the profile panel: the measured curve is flatter than the parabola, low at the
  centre and high at the wall. Nothing is miscalibrated; each voxel is an average over its
  resolution cell.
- The echo centre is 2.47–2.60 MHz on a 3 MHz probe. Had the estimator used 3 MHz, every
  velocity would read about 18 % low (Learn 11 shows the same effect).
- Try it: in step 1, change the number of angles and run steps 2 to 4 again. Fewer angles
  cost less but give a blurrier, noisier map; more angles lower the Nyquist velocity.

## Sources

- Bercoff et al., *Ultrafast compound Doppler imaging: providing full blood flow
  characterization*, IEEE TUFFC 58(1), 134–147 (2011).
  [doi:10.1109/TUFFC.2011.1780](https://doi.org/10.1109/TUFFC.2011.1780)
- Kasai, Namekawa, Koyano, Omoto, *Real-time two-dimensional blood flow imaging using an
  autocorrelation technique*, IEEE Trans. Sonics Ultrason. 32(3), 458–464 (1985).
  [doi:10.1109/T-SU.1985.31615](https://doi.org/10.1109/T-SU.1985.31615)
- Demené et al., *Spatiotemporal clutter filtering of ultrafast ultrasound data highly
  increases Doppler and fUltrasound sensitivity*, IEEE Trans. Med. Imaging 34(11),
  2271–2285 (2015). [doi:10.1109/TMI.2015.2428634](https://doi.org/10.1109/TMI.2015.2428634)
- Loupas, Powers, Gill, *An axial velocity estimator for ultrasound blood flow imaging,
  based on a full evaluation of the Doppler equation by means of a two-dimensional
  autocorrelation approach*, IEEE TUFFC 42(4), 672–688 (1995).
  [doi:10.1109/58.393110](https://doi.org/10.1109/58.393110)
