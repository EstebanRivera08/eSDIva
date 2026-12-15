---
icon: lucide/box
---

# 2. A 3-D B-mode volume with a matrix probe

[Scripts on GitHub](https://github.com/EstebanRivera08/eSDIva/tree/main/examples/advanced/02_3d_phantom_volume)

A full volume-imaging chain, from a tissue phantom to a measured 3-D B-mode. A 32 × 32
matrix probe at 3 MHz fires 25 diverging waves, every element records, and a 3-D
delay-and-sum adds them up. Five steps, each opening with a question; the whole chain
runs in a few minutes.

```bash
uv run examples/advanced/02_3d_phantom_volume/step1_define_phantom_TX_RX.py  # prints the setup
uv run examples/advanced/02_3d_phantom_volume/step2_preview_phantom.py       # seconds
uv run examples/advanced/02_3d_phantom_volume/step3_acquire_RF.py            # a few minutes
uv run examples/advanced/02_3d_phantom_volume/step4_beamforming.py           # seconds
uv run examples/advanced/02_3d_phantom_volume/step5_visualize_volume.py      # seconds
```

Step 1 is the parameter file the other steps import. Its default scenario, `vermon`, is
the laptop run (about 3 minutes in all, the figures below); `zeus5` and `zeus10`
(`SCENARIO=zeus5`) are the desktop runs, a larger probe and hours of simulation. Step 3 saves the RF to
`out/vermon/RF/` (a stopped run resumes, a changed setup is refused); step 4 saves the
beamformed volume to `out/vermon/IQ/`, which step 5 reads. The 3-D scenes share their
look through `helpers.py`.

**Before you start.** This study builds on diverging waves (Learn 04), IQ (Learn 06), delay-and-sum (Learn 09) and coherent compounding (Learn 10). The `learn/` lessons explain each idea from scratch.

## Step 1: the probe, the phantom and the transmits

**What phantom?** `make_phantom` scatters random points with random amplitudes, scaled
by an echogenicity map: an empty cyst (r = 2 mm), two tubes and a sphere four times
brighter than the tissue, and thin wires to read the point width at three depths. The
sphere sits 2 mm off the central plane, so it only appears in the y = +2 mm slice: the
image is truly 3-D. About 23 000 scatterers, 10 per resolution cell, which
is what fully developed speckle needs.

**Why diverging waves?** Each transmit is delayed as if it came from a point *behind* the
probe (a virtual source), so one shot lights the whole volume. But a diverging wave only
covers the cone through the probe edges: with a half-aperture `a` and a source at
lateral `r`, depth `z_s` behind the probe, it reaches `a + (a − r)·z/z_s` sideways at
depth `z`. The 25 sources are placed so every corner of the volume sits inside every
cone. A corner left out gives no error message, only an image that darkens there.

**Why impulse responses?** A real probe filters the pulse on the way out and again on the
way back. Step 1 gives both the transmit and the receive side a 2-cycle response, so the
echo has a realistic bandwidth.

## Step 2: look before simulating

The truth in three planes, then the probe, the virtual sources (amber, behind the probe)
and the scatterers in 3-D, each as bright as its echo, and the targets as solids.

![step 2: phantom truth](../expected/advanced/02_3d_phantom_volume/vermon_phantom_preview.png)
![step 2: probe, virtual sources and scatterers](../expected/advanced/02_3d_phantom_volume/vermon_phantom_setup.png)
![step 2: the targets](../expected/advanced/02_3d_phantom_volume/vermon_phantom_cloud.png)

## Step 3: acquire the RF

`Reception(method="spectral").sequence_rf(out_path=...)` simulates the 25 transmits one at
a time and saves each to disk. Every element records every transmit: 25 × 1024 channels.

## Step 4: beamform, add up, measure

**How is the volume formed?** `das_volume` beamforms each transmit on its own (Learn 09,
in 3-D). Each transmit is described by its virtual source (`virtual_source_mm`; a plane
wave would use `angles_deg` instead). The 25 beamformed volumes are summed coherently
(Learn 10), which builds a sharp focus everywhere, and `RF2IQ` along depth gives the
envelope (Learn 06). A gain that depends only
on depth, taken from the speckle, evens out the brightness, and 30 dB of grey shows it.

**Is it right?** Step 4 measures each target against the speckle around it:

| | Measured | Truth |
|---|---|---|
| Empty cyst | −16.3 dB | no echo at all |
| x4 tube / x4 tube below the cyst | +14.0 / +10.4 dB | +12 dB |
| x4 sphere, off the central plane | +10.8 dB | +12 dB |
| Speckle mean / SD | 1.75 | 1.91 (fully developed speckle) |
| Wire width across the beam (z = 11 / 15 / 19 mm) | 0.80 / 1.10 / 1.40 mm | |

![step 4: B-mode in three planes](../expected/advanced/02_3d_phantom_volume/vermon_bmode.png)
![step 4: truth against image](../expected/advanced/02_3d_phantom_volume/vermon_slices_compare.png)

## Step 5: the volume in 3-D

The same volume, drawn from the saved IQ. Weak echoes are see-through, so the wires,
tubes and sphere stand out; then three cut planes through the cyst, with the −6 dB surface
of the bright targets in gold.

![step 5: volume](../expected/advanced/02_3d_phantom_volume/vermon_volume_3d.png)
![step 5: cut planes](../expected/advanced/02_3d_phantom_volume/vermon_mpr_3d.png)

## What you can observe in this example

- In the truth-against-image figure, every target is where the phantom put it. The cyst
  is a dark hole with soft edges: its rim is blurred by the point spread, so it does not
  reach −∞, it stops around −16 dB.
- The sphere only shows up in the y = +2 mm column and in the 3-D views. In 2-D you would
  have missed it.
- The wires look like short horizontal dashes: wider across the beam than along it. Their
  width grows with depth (0.8 → 1.4 mm) because the fixed probe sees deeper points under
  a smaller angle.
- The speckle is grainy everywhere but its statistics are close to the textbook value
  (1.75 against 1.91): enough scatterers per cell to trust the contrast numbers.
- In the 3-D volume, the bright targets glow and the cyst is simply missing: you are
  looking at the same data as the slices, from the outside.
- Try it: in step 1, remove the outer ring of virtual sources (keep the first 9) and run
  steps 3 to 5 again. Watch the edges of the volume and the wire widths.
