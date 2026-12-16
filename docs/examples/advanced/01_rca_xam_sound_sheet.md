---
icon: lucide/layers
---

# 1. A nonlinear sound sheet from a row-column probe

[Scripts on GitHub](https://github.com/EstebanRivera08/eSDIva/tree/main/examples/advanced/01_rca_xam_sound_sheet)

Nonlinear sound-sheet microscopy (Heiles et al., 2025) images microbubbles in a thin
sheet that a row-column addressed (RCA) probe sweeps through a volume. eSDIva is a
linear simulator, yet the whole transmit sequence is linear fields plus arithmetic on
them. This study builds it in three steps, each opening with a question.

```bash
uv run examples/advanced/01_rca_xam_sound_sheet/step1_xam_sequence.py    # ~70 s, mostly the movie
uv run examples/advanced/01_rca_xam_sound_sheet/step2_sheet_and_sweep.py # seconds
uv run examples/advanced/01_rca_xam_sound_sheet/step3_sheet_in_3d.py     # seconds
```

Step 1 holds the probe, the X-wave and the three pulses; steps 2 and 3 import them.
The movie code lives in `helpers.py`.

## Step 1: the probe and the three pulses

**What is a row-column probe?** N column bars crossed with N row bars on one face:
2N channels instead of N². `RowColumnAddressedTransducer` builds both sets as ordinary
linear arrays (`rca.columns`, `rca.rows`); here 64 + 64 bars at 15.6 MHz, pitch ≈ λ.

**What does it fire?** A 52-bar sub-aperture split in two halves that send plane waves
tilted toward each other at ±20°: an X-wave. Cross-amplitude modulation (xAM) fires it
three times: TX1 both halves, TX2 the left half, TX3 the right half. Same delays, so the
three fields share one time axis and subtract sample by sample.

**Why three pulses?** A tissue echo is linear in the pressure, so TX1 − TX2 − TX3
cancels it (the script prints 1.9e-5 of the peak: float32 round-off). A bubble's echo
also has a part in p², and (p_L + p_R)² − p_L² − p_R² = 2·p_L·p_R survives, but only where
both pulses are present at the same instant: a sheet along the bisector. The square is a
*model* of the bubble, not simulated nonlinear propagation.

The movie shows the three pulses, the linear combination that cancels and the
nonlinear one that survives, then each panel's RMS map:

<video controls muted loop playsinline preload="metadata" style="width:100%;display:block;margin:0 auto">
  <source src="../../expected/advanced/01_rca_xam_sound_sheet/step1_xam_sequence.mp4" type="video/mp4">
</video>

## Step 2: how thin is the sheet, and how is it swept?

The script compares the time-RMS maps of the linear X-wave (TX1) and of xAM:

| | Linear TX1 | xAM |
|---|---|---|
| Brightest point more than 0.6 mm off the bisector, z = 3 mm | −2.1 dB | −18.0 dB |
| −6 dB width on the bisector, z = 2 to 6 mm | 0.12 to 2.52 mm | 0.20 mm at every depth |

**How is the sheet swept?** In a homogeneous medium a slid sub-aperture radiates the same
field, only translated. So `Field.transform` moves the sheet instead of simulating it
again. The script checks one slide of 8 bars against a new simulation: they differ by
2.5e-6 of the peak. Seven sheets, 4 bars apart, are fired at different times, so they
add as power.

![step 2](../expected/advanced/01_rca_xam_sound_sheet/step2_sheet_and_sweep.png)

## Step 3: the sheet in 3-D

The same three pulses on a plane along the bars show the sheet face-on: it runs the
whole length of the bars. Both xAM planes are drawn with the probe, each array coloured
by its apodization (the 52 fired columns stand out).

![step 3](../expected/advanced/01_rca_xam_sound_sheet/step3_sheet_in_3d.png)

## What you can observe in this example

- In the movie, the linear combination (panel d) stays dark the whole time: three
  pulses that each light up the medium add up to nothing for a linear scatterer.
- Panel e only lights up where the two tilted wavefronts meet. That meeting point
  slides down the bisector, and its trace is the sheet.
- In the step 2 figure, the linear map is bright almost everywhere the two halves
  overlap, and its central lobe changes a lot with depth. The xAM map keeps one thin
  line, 0.20 mm wide from 2 to 6 mm, with everything else more than 18 dB down.
- The swept panel is seven copies of one simulation, moved. Nothing new was simulated,
  and the check says moving is as good as recomputing here.
- Try it: change `ALPHA_DEG` in step 1 and watch the sheet get thinner or wider and the
  crossing zone get shorter or deeper.

## Sources

- Heiles et al., *Nonlinear sound-sheet microscopy: imaging opaque organs at the
  capillary and cellular scale*, Science 388, eads1325 (2025).
  [doi:10.1126/science.ads1325](https://doi.org/10.1126/science.ads1325)
