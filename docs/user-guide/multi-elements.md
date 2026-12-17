---
icon: lucide/layout-grid
---

# Multi-element Transducers

Arrays of independently driven elements — electronic steering and focusing via
per-element delays and apodization. See the
[Transducers API](../api/transducers.md) and
[Example 3 — Multi-element 3-D](../examples/learn/03_array_focusing_cw.md).

| | |
|---|---|
| ![Linear array](assets/gallery_linear.png) | ![Convex array](assets/gallery_convex.png) |
| ![Matrix array](assets/gallery_matrix.png) | ![Custom array](assets/gallery_custom_helmet.png) |

Radiated pressure fields for these arrays live in the [Emission guide](emission.md).

## At a glance

| Type | Layout | Steering |
|------|--------|---------|
| `LinearArrayTransducer` | 1-D row along X | Lateral + depth (XZ) |
| `ConvexArrayTransducer` | Elements on convex arc | Wide-angle sector |
| `MatrixArrayTransducer` | 2-D grid of elements | Full 3-D volumetric |
| `CustomTransducer` | Arbitrary positions | Per-element definition |

## Basic usage

```python
from esdiva.transducers import LinearArrayTransducer

tx = LinearArrayTransducer(
    n_elements=64,
    element_width_mm=0.25,
    element_height_mm=12.0,
    kerf_mm=0.05,
    no_sub_x=2,
    no_sub_y=4,
    frequency_Hz=5e6,
)

# Focus at (x=0, y=0, z=30 mm)
tx.compute_delays(focus_mm=[0, 0, 30])
tx.compute_apodization(focus_mm=[0, 0, 30], FoverD=2.0)
```

Delays and apodization can be recomputed for any focal point without recreating the transducer object.

## Elevation lens

A linear array focuses electronically in the imaging plane but **not** in
elevation — the out-of-plane direction the image cannot show. Real probes add an
acoustic lens; eSDIva models it as geometry, curving each element's patches onto a
cylindrical arc when you pass `elevation_radius_mm`.

```python
tx = LinearArrayTransducer(
    n_elements=64, element_width_mm=0.108, element_height_mm=4.0,
    kerf_mm=0.002, no_sub_x=1, no_sub_y=6,
    elevation_radius_mm=12.0,          # RADIUS of curvature (not the focal depth)
    frequency_Hz=12.5e6,
)
tx.elevation_focus_depth_mm     # 11.832 mm — where it actually focuses
tx.elevation_lens_sag           # +1.678e-4 m, signed
```

`no_sub_y` must be ≥ 2, or there are no patches to put on the curve.

!!! warning "`elevation_radius_mm` is a radius, like `radius_of_curvature_mm` on the circular transducers"
    It is the lens **radius of curvature** (the datasheet value, the Field II
    `xdc_focused_array` `Rfocus`), *not* the depth the beam converges at. The lens
    face sits at `z = 0`, so the arc's centre of curvature — the point every patch
    is equidistant from, i.e. the true line focus — is one sagitta `h²/(8R)`
    *shallower* than `R` (0.17 mm for a 4 mm aperture at `R = 12 mm`). Read the real
    depth from `elevation_focus_depth_mm`. `FocusedCircularTransducer` is the same (rim datum, focus at
    `R − sag`); on the spherical caps the apex is the datum, so focus and radius coincide.

**Sign — concave or convex.** Positive curves the surface away from the medium
(concave, converging: an ordinary lens). Negative bulges it into the medium
(convex, diverging), spreading the elevation beam; its focus is virtual and
`elevation_focus_depth_mm` is then negative. A flat aperture returns `inf`.

**Why it matters for measurements.** The elevation beam at the focus is ≈ `λ·z/H`
wide — 0.36 mm for a 4 mm aperture at 12 mm, vs 1.7 mm unfocused at 22 mm. Any
quantity averaged over the resolution cell inherits that width: a Doppler velocity
is the power-weighted mean over the cell, so an unfocused elevation aperture reads
a vessel comparable to the beam as slower than it is. See
[Flow Simulation](flow-simulation.md).

### Any lens shape: `elevation_profile_mm`

The circular arc is one profile among many. Pass the element surface itself as
`y_mm -> z_mm` (`+z` toward the medium) to model a parabolic, aspheric or optimised
lens. The rims are placed at `z = 0` and the face is cut into `no_sub_y` strips of
equal arc length, exactly the circular case's tiling when the profile is a circle.

```python
tx = LinearArrayTransducer(
    n_elements=64, element_width_mm=0.108, element_height_mm=4.0,
    kerf_mm=0.002, no_sub_x=1, no_sub_y=8,
    elevation_profile_mm=lambda y: y**2 / 24,   # parabola, 12 mm apex radius
    frequency_Hz=12.5e6,
)
tx.elevation_lens_sag   # signed centre recession, used by Reception's time origin
```

`elevation_radius_mm` and `elevation_profile_mm` are exclusive. `ConvexArrayTransducer`
takes both (and now a signed, convex `elevation_radius_mm` too). One such element on
its own is an `ElevationProfileTransducer`. A free profile has no single focus, so
`elevation_focus_depth_mm` returns `nan`.

A lens can also *diverge*: a convex face, e.g. `lambda y: -y**2 / 10`, spreads the
elevation beam so one transmit covers a thick volume instead of a slice, the idea of
the multilens probe. Any polynomial works; a cubic one widens and tilts the beam at
once. Worked example:
[Any elevation lens](../examples/features/elevation_lens_profile.md).

![Elevation beams: flat, converging, cubic](../examples/expected/features/elevation_lens_profile_2.png)

## Row-column addressed (RCA) probe

An RCA is an N×N matrix whose crossings are wired two ways: N "column" strips on top,
N "row" strips below, 2N channels for 3-D imaging instead of N². Each set focuses in
one direction only. `RowColumnAddressedTransducer` builds the matrix once and exposes
both sets as linear arrays, so everything above works on each. A lens is a shaped
crossing: pass `element=` (e.g. a diverging `RadialProfileTransducer` cap) and every
crossing carries it, as in `MatrixArrayTransducer(element=...)`.

```python
from esdiva.transducers import RowColumnAddressedTransducer

rca = RowColumnAddressedTransducer(
    n_elements=64, element_width_mm=0.09, kerf_mm=0.01,
    frequency_Hz=15.6e6,
    # element=RadialProfileTransducer(...) puts a lens on every crossing
)
rca.matrix           # the N x N crossings both sets are wired from
rca.columns          # bars along y, steer in x  -> Emission(rca.columns)
rca.rows             # bars along x, steer in y  -> Reception(rca.columns, rca.rows)
rca.bar_length_mm    # DAS(..., rca.columns, rca.rows, ...) measures paths to the bars
rca.transform(T)     # moves all three
```

Rows and columns are the same crossings; only one set is active in a simulation. `rca.show()` colours
each set by its own apodization (`scalars="Delays"` for delays), with one colour bar
each, and draws the rows `offset_mm` (default 0.1 mm) behind the columns so the two
don't flicker. The offset is display only. See
[advanced study 1](../examples/advanced/01_rca_xam_sound_sheet.md) for an xAM sound-sheet
sequence on it.

!!! note "The time origin already accounts for the curve"
    The curved surface sits off the `z = 0` plane the beamformer measures depth
    from, so reception subtracts the signed sag (once per aperture) from
    `coords["t0"]`. Nothing to do at the call site — a point target lands at its
    true depth for flat, concave and convex apertures alike. Emission needs no such
    term: its `t0` is a physical origin, not a beamforming reference.
