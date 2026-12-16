---
icon: lucide/target
---

# 4. The multilens probe: one lens element, then the whole matrix

[Scripts on GitHub](https://github.com/EstebanRivera08/eSDIva/tree/main/examples/advanced/04_multilens)

The multilens probe of Haidour et al. (2025) widens each element's beam with a
diverging two-material lens, then tiles 252 of them on an 18 × 14 grid (5.48 mm pitch,
1 MHz) for 3-D imaging. eSDIva has no refraction, so the lens becomes a curved rigid cap
with the same aperture phase. Two steps, each opening with a question; step 2 reuses the
cap of step 1, and study 5 reuses both.

```bash
uv run examples/advanced/04_multilens/step1_element_fit.py   # minutes the first time, then cached
uv run examples/advanced/04_multilens/step2_matrix_psf.py    # ~40 s laptop; ESDIVA_MACHINE=desktop: >10 min
```

Step 1 saves its fitted cap to `out/aspheric_fit.npz`; delete it to fit again. Step 2
runs by default with laptop settings (12 patches per cap), which give the figures and
the table below; `ESDIVA_MACHINE=desktop` uses 20 patches per cap. Both render the
volume on a 0.5 mm voxel: a 1 mm voxel steps over the ~1.5 mm main lobe, halves the
image peak and makes every lobe look 6 dB stronger (tested).

**Before you start.** This study builds on curved elements and their tiling (application
`custom_surface_element.py`), the PSF (Learn 07), delay-and-sum (Learn 09), diverging
waves (Learn 04) and grating lobes (feature example `sparse_spiral_array.py`). The `learn/`
lessons explain each idea from scratch.

## Step 1: which rigid cap behaves like the lens?

**Against what?** The paper's measured directivity: a Bessel bell that crosses −6 dB at
33.17°. Each cap is compared with `visualize_element` (profile, directivity, mesh, field).

**Which caps?** An axisymmetric cap is even in r, so its sag is a sum of even powers,
`z(r) = −λ·Σ c_k (r/R)^{2(k+1)}`. Three candidates:

1. **Refractive doublet**: the lens's own Snell sag, `−(n₂−n₁)·(R − √(R² − r²))`, no fit.
   Reaches about 30°.
2. **Strictly convex cap**: four terms with c_k ≥ 0, so the sag falls monotonically.
   Fitted (D ≈ 4.5 mm), about 34°.
3. **Free aspheric**: the same terms, any sign, so a central dimple may form. Fitted
   (D ≈ 3.8 mm), about 34°, its shoulder pulled in a little tighter.

**How is it fitted?** Mean squared dB mismatch inside ±40°, bounded Nelder–Mead. With a
free diameter the loss has several minima, so the fit restarts from several diameters
and keeps the best. Matching the main lobe alone is nearly degenerate (a smooth convex
cap and a dimpled one fit almost the same bell): the coefficient sign is what separates
"best convex" from "best free".

![step 1: refractive doublet](../expected/advanced/04_multilens/step1_element_fit_refraction.png)
![step 1: strictly convex cap](../expected/advanced/04_multilens/step1_element_fit_convex.png)
![step 1: free aspheric](../expected/advanced/04_multilens/step1_element_fit_aspheric.png)

The free-aspheric fit iterate by iterate, the dimple forming as the directivity closes
on the bell:

![step 1: the fit converging](../expected/advanced/04_multilens/step1_element_fit_optimization.gif)

## Step 2: what does a point look like through the whole matrix?

**What sequence?** The paper's synthetic aperture: each of the 16 central caps (the
middle 4 × 4) fires one diverging wave, every cap of the probe receives with uniform
weight, and the 16 images are summed coherently. The probe is a `MatrixArrayTransducer`
with the free-aspheric cap as its `element` (252 copies), three points at 30, 45 and 60 mm.

**Where does a lens cap sit for the beamformer?** At its phase centre: the point its wave
appears to come from, about 2.4 mm *behind* the aperture. The cap finds it from its own
field (`element_lens_centers`, `element_lens_delays`; feature example
`lens_phase_center.py` shows how). Its shape alone would mislead here: the fitted cap has
a dimple in its centre, and a circle fitted to it lands 0.5 mm off. The matrix carries the
phase centre for every cap, and `DAS` measures each path from there, on transmit and on
receive. The test: the same echoes beamformed with flat cells at z = 0, then with the
caps, lateral −6 dB width:

| Depth | Flat cells at z = 0 | **Caps (phase centre)** |
|---:|---:|---:|
| 30 mm | 3.31 mm | **1.28 mm** |
| 45 mm | 2.94 mm | **1.72 mm** |
| 60 mm | 2.54 mm | **2.07 mm** |

The volume, rendered like the paper's Fig. 2 (grey, −30 dB window) under the
probe; then the xz slice, the lateral profiles and the xy grating-lobe star:

![step 2: point PSF volume](../expected/advanced/04_multilens/step2_matrix_psf_probe.png)
![step 2: slices](../expected/advanced/04_multilens/step2_matrix_psf_slices.png)

## What you can observe in this example

- Step 1 prints each cap's −6 dB half-angle next to the paper's 33.17°: the lens's own
  shape reaches about 30°, both fitted caps about 34°. In the directivity panels, look at
  the shoulder near ±45°: no cap removes it, because one rigid surface can only change the
  phase across the aperture, not bend the wave the way two lens materials do.
- The convex and the free cap fit almost the same bell with quite different shapes (one
  dimpled, one not). The animation shows the dimple growing while the directivity barely
  moves: matching only the main lobe leaves the shape loosely defined.
- Step 2 prints the table above: at every depth the point is wider when the beamformer
  assumes flat cells at the aperture plane, about twice as wide at 30 mm. The
  curvature of each little lens is part of the delay, so the beamformer has to know it.
- The point widens with depth (1.28 → 2.07 mm): the fixed array sees deep points under a
  smaller angle.
- In the xy slice you will see an eight-armed star around each point. The pitch is 5.48 mm,
  3.6 wavelengths, so these are grating lobes of the array, as in the paper (step 2
  prints them near −23.5 to −24 dB; the paper reports −22.4 dB and 1.06 mm at 30 mm).

## Sources

- Haidour et al., *Multi-lens ultrasound arrays enable large scale three-dimensional
  micro-vascularization characterization over whole organs*, Nature Communications 16
  (2025).
  [doi:10.1038/s41467-025-64911-z](https://doi.org/10.1038/s41467-025-64911-z)
