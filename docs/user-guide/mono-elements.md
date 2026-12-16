---
icon: lucide/circle
---

# Mono-element Transducers

Single-element circular transducers. Focusing comes from the physical curvature of
the surface, not electronic delays. See the [Transducers API](../api/transducers.md)
for full parameters and [Example 2 — Mono-element Fields](../examples/learn/02_piston_and_bowl_cw.md).

| | | |
|---|---|---|
| ![Flat circular](assets/gallery_flat_circular.png) | ![Concave circular](assets/gallery_concave.png) | ![Focused circular](assets/gallery_focused_circular.png) |

The radiated pressure fields for these transducers live in the [Emission guide](emission.md).

## At a glance

| Type | Shape | Focusing |
|------|-------|---------|
| `FlatCircularTransducer` | Flat disk | None — diverging field |
| `ConcaveCircularTransducer` | Spherical bowl | Geometric (focus at z > 0) |
| `ConvexCircularTransducer` | Spherical dome | Geometric (diverging) |
| `FocusedCircularTransducer` | Cylindrical arc | Line-focus along one axis |

All mono-element transducers have `n_elements = 1`. Electronic delays have no effect — focusing is achieved through the physical curvature of the surface.

### Z-convention

For all curved circular transducers the **rim is at z = 0**. The `focus_mm` parameter sets the axial depth from the rim to the geometric focus:

```python
tx = ConcaveCircularTransducer(
    diameter_mm=64.0,
    focus_mm=63.0,   # radius of curvature = focal length (datasheet Rfocus)
    frequency_Hz=0.5e6,
    no_sub_diameter=30,
)
```

For the spherical caps `focus_mm` is the **radius of curvature** (= focal length,
the datasheet `Rfocus`): with the apex at `z = 0` the geometric focus lands at
`z = focus_mm`, so here radius and focal depth coincide. `focus_mm = D/2` gives a
hemisphere. (The linear-array `elevation_focus_mm` uses the same radius convention
but a rim datum, so there they *don't* coincide — see
[Multi-element § Elevation lens](multi-elements.md#elevation-lens).)

## Arbitrary elevation profiles

The rectangular counterpart of the radial cap: `ElevationProfileTransducer` is one
rectangle, straight along its width (x) and curved along its height (y) by any
profile `z(y)` in mm. It is the element of every lensed array: a
`LinearArrayTransducer` given the same `elevation_profile_mm` is this element copied
along x.

```python
from esdiva.transducers import ElevationProfileTransducer

el = ElevationProfileTransducer(
    element_width_mm=0.3, element_height_mm=4.0,
    elevation_profile_mm=lambda y: y**2 / 24,   # concave parabola: converges
    no_sub_x=1, no_sub_y=8, frequency_Hz=5e6,
)
el.elevation_lens_sag   # +1.67e-4 m: centre recessed below the rims at z = 0
```

## Arbitrary radial profiles

`ConcaveCircularTransducer` and `ConvexCircularTransducer` are the two spherical
cases of a more general element: any axisymmetric cap `z(r)`. When the surface is
not a sphere — an aspheric lens, a refractive doublet, a measured profile —
describe it directly with `RadialProfileTransducer`, giving the radial sag as a
callable `z(r)` in mm:

```python
from esdiva.transducers import RadialProfileTransducer

# A shallow convex (diverging) cap: z dips as r grows.
tx = RadialProfileTransducer(
    diameter_mm=0.6,
    surface_sag_mm=lambda r: -0.05 * r**2,   # z(r) in mm, any axisymmetric profile
    frequency_Hz=15e6,
    no_sub_diameter=40,
)
```

It tiles the surface into rectangular patches with the same ring-based
`subdivide_radial` the spherical caps use (see
[Geometry Functions](geometry.md)), so flat piston, bowl, dome and aspheric
profiles share one engine — the circular classes are convenience wrappers around a
fixed spherical `z(r)`. The highest point of the profile is pinned to `z = 0`; a
pure z-shift leaves the far-field directivity unchanged.

A curved cap's wave does not start at the aperture plane, so a beamformer must not
measure its paths from there. `tx.element_lens_centers` is the point the wave appears to
come from, its *phase centre*, and `tx.element_lens_delays` the time the wave passes it.
Both come from the cap's own field (a fit of the far-field phase of `Emission`, about
0.1 s, done once and kept), which `DAS` reads. `tx.virtual_source_m` is the centre of
curvature from the shape alone: close to the phase centre for a sphere, but off for an
aspheric or dimpled cap ([Lens phase centre](../examples/features/lens_phase_center.md)
shows a 0.5 mm miss and its cost in the image). Fitting such a profile to a target
directivity, and imaging with it, is
[Advanced study 4](../examples/advanced/04_multilens.md), steps 1 and
[2](../examples/advanced/04_multilens.md#step-2-what-does-a-point-look-like-through-the-whole-matrix).
