---
paths:
  - "src/esdiva/transducers/**"
---

# Transducer Design Rules

## Why Rectangular Patches

All transducer geometries decompose into small rectangular patches because the SIR
has a closed-form trapezoidal solution only for rectangles (see physics-context rule).
Patch dimensions must satisfy far-field condition: w << sqrt(4*l*c_0/f).

`no_sub_x` and `no_sub_y` control subdivision density and simulation accuracy.

## Coordinate System

- X: Lateral (across array elements)
- Y: Elevation (perpendicular to imaging plane)
- Z: Axial (beam propagation, depth)

## Z-Convention for Curved Transducers

Apex (surface centre) at z = 0, matching Field II `xdc_concave`/`xdc_convex`
and transducer datasheets. Focus/medium in +z direction.
- **ConcaveCircular**: apex at z = 0, rim at z = +sag, focus at z = +radius_of_curvature_mm (= R)
- **ConvexCircular**: apex at z = 0, rim at z = -sag, virtual focus at z = -R
- **FocusedCircular**: rim-referenced (2026-07-02, Field II lens convention) — face
  (curved-axis rim) at z = 0, centre line dished back to z = -sag; exposes
  `elevation_lens_sag = sag`; line focus at z = R − sag (every patch exactly R away;
  measured 2026-12-17, spread 0 vs 0.019 mm at z = R for D 10, R 20)
- **FlatCircular**: entire face at z = 0

`sag = R - sqrt(R^2 - (D/2)^2)`

### Elevation lens datum (LinearArray / ConvexArray)

The cylindrical elevation lens (`elevation_radius_mm`) is **rim-referenced**: the element
face (rim, at `y = ±height/2`) sits at `z = 0` and the surface dishes **back** toward the
backing, so the centre (`y = 0`) is the deepest point at `z = -sag_edge`, where
`sag_edge = R - sqrt(R^2 - (height/2)^2)` and `R = elevation_focus`. This matches Field II
`xdc_focused_array` / `xdc_convex_focused_array`, which keep the flat element face at z = 0.
(`FocusedCircular` uses the same rim-referenced datum since 2026-07-02.)

`elevation_lens_sag` is **settable**: subclasses supply the geometric default via
`_default_elevation_lens_sag()`; assigning a value in metres overrides it (needed for
`FieldIITransducer` imports — or pass `elevation_radius_mm=` to the import, which
computes the sag from the imported patches' elevation extent). Assign `None` to
restore the default.

`elevation_radius_mm` is **SIGNED**: `+R` = concave (converging, centre recessed to
`z = -sag`), `-R` = convex (diverging, centre protruding to `z = +sag`). `|R|` must be
>= `height/2` and `no_sub_y >= 2`. `elevation_lens_sag` carries that sign.

**The radius is NOT the focal depth.** Because the rim is the `z = 0` datum, the arc's
centre of curvature — the point every patch is exactly `|R|` from, i.e. the true line
focus — sits one sagitta shallower, at `|R| - sag`. Read it from the
`elevation_focus_depth_mm` property (negative = virtual focus for a convex lens, `inf`
for flat). Verified: patch-to-focus distances spread < 1 nm, mean = `|R|`.

Reception **SUBTRACTS** the signed lens sag `elevation_lens_sag / c` **per aperture**
(TX once, RX once) from `coords["t0"]`. Derivation: a beamformer measures depth from the
`z = 0` element-centre plane, but the radiating surface is displaced from it — recessed
by one sagitta for a concave lens, so every path is that much LONGER and the echo arrives
LATE; protruding for a convex one, so paths are SHORTER. The subtraction puts the echo
back at its true geometric depth, and the sign makes one formula cover concave, convex
and flat (`sag = 0`, a no-op).

⚠️ **This was wrong until 2026-09-11 — it ADDED the sag.** A sign error here does not
blur or distort anything: it displaces the whole image in depth by **2·sag**, with sharp
PSF, correct speckle and healthy metrics — which reads as a calibration error, not a bug.
Measured on a 4 mm aperture with `R = 12 mm` (sag 168 µm): a point target at 12 mm
beamformed to **12.335 mm** (+2·sag) with the add, **12.165 mm** (+1·sag) with the term
suppressed, and **11.995 mm** (±0.01, the grid floor) once subtracted. Depth-independent,
and unchanged from `no_sub_y` 2 → 10. Guarded end-to-end by
`tests/unit/test_psimulation/test_lens_time_origin.py` (flat / concave / convex), which
also asserts the tolerance is tighter than 2·sag so the guard has teeth.

**Emission needs no such term and has none** — its `t0` is a physical time origin, not a
beamforming reference, so the curved surface is already fully accounted for by the patch
geometry. Verified: adding a lens shifts the measured field onset by +88.0 ns against a
geometric prediction of +88.5 ns (one sample at 125 MHz).

With this, a native elevation-focused linear matches Field II pulse-echo RF at lag 0
(corr ~0.97 single scatterer; residual is curved-patch far-field discretization, improves
with `no_sub_y`).

### Free elevation profiles (2026-11-23)

`elevation_profile_mm` (callable `y_mm -> z_mm`, +z toward medium) generalises the arc on
`LinearArrayTransducer`, `ConvexArrayTransducer` and the
mono-element `ElevationProfileTransducer`. One tiler for all:
`geometry_utils.elevation_profile_quads` — equal-ARC-LENGTH strips along y, rims averaged
onto z = 0, signed `elevation_lens_sag = −z(0)` after that datum. `elevation_radius_mm=R`
is now sugar for `circular_elevation_sag(R)` through the same tiler; it reproduces the old
equal-angle quads to ~1e-11 m and the regression golden passed unchanged (the guard).
Exclusive with `elevation_radius_mm`; `elevation_focus_depth_mm` is `nan` for a free profile.

### RCA

`RowColumnAddressedTransducer` is a CONTAINER, not a `TransducerBase` (rebuilt
2026-12-16): one `MatrixArrayTransducer` N×N face (`.matrix`, optional `element=` lens
on every crossing) wired two ways — `.columns` (crossings tied by column, elements along
x) and `.rows` (tied by row; built turned −90° then `transform(ROT_Z_90)` so its own
frame has elements along x). Both are `_TiedArray(LinearArrayTransducer)`: linear
delays/apodization API, patches = the matrix's crossings (same set, tested). Old
`elevation_radius_mm`/`elevation_profile_mm` on RCA removed (lens per bar along its own
length, no cross-term: unphysical). `no_sub_x/no_sub_y` are now per crossing.

`MatrixArrayTransducer(element=...)`: any single-element transducer copied onto every
cell (patch CENTRES must fit within the pitch — corners of a curved face poke ~1 %
past the rim); the matrix carries the element's patch frames, `elevation_lens_sag` and
lens. `element_lens_centers` / `element_lens_delays` (base, default = centres / 0) are
what DAS measures element paths from. `RadialProfileTransducer` fits them from its own
field (2026-12-16): far-field phase centre (complex monochromatic `Emission` on an arc
30·D²/λ away, main lobe to −20 dB, |P|²-weighted line fit in cos θ then exact
Gauss-Newton) and on-axis group delay (fc ± 1 %); ~0.1 s, cached per fc, kept by copies.
`virtual_source_m` (circle fit of the sag) was REMOVED (study 05 migrated; `CustomTransducer` carries each element's lens too). DAS t_ref for a `virtual_source_mm` BEHIND lensed elements: start = tau + lens delay, minus d/c (was + lens delay twice wrong; guard test_das.py::test_virtual_source_event_of_a_lensed_element). Why not the circle:
the multilens cap is dimpled (sag −0.30 at centre, ~0 at r 0.8, −1.03 at rim) → circle
−1.82 mm vs field −2.34 mm; step 2 widths 1.53/1.99/2.13 → 1.28/1.72/2.07 mm, depth error
−0.3..−0.4 → 0. Rejected alternative: a (ρ, z) phase lookup table in DAS (1–2 dB worse
PSLR/ISLR on sphere/parabolic caps, noisy group delay; fresh-context review). Sphere: the
far-field fit narrows slightly but shifts depth −0.2..−0.3 mm (known residual).
**CONVERGING caps (fit lands in front, z_c > 0) → deepest face point, delay 0** (user
decision 2026-12-16: nothing starts at a focus; same as an elevation-focused linear
array, whose sag shifts t0). Measured on bowls R20/R10 D8 3 MHz (scratchpad
review/bowl_apex.py): focus model (virtual source at focus, τ − d before it) was 9–11 mm
wrong beside the bowl at focal depth (outside the focusing cone) and 0.2–0.4 mm late on
axis (field-fit delay bias); deepest point exact on axis, ≤ 0.37/0.77 mm off axis. So no
lens delay is ever positive and DAS has no "before the focus" branch.

## focus_mm Definition (Concave / Convex / Focused)

`focus_mm` = **focal length = radius of curvature** (the datasheet value, =
Field II `xdc_concave` `Rfocus`). `R = focus_mm` directly.
- `focus_mm = D/2` → hemisphere (`R = D/2`)
- Must satisfy `focus_mm >= D/2` (aperture radius); else ValueError
- Stored internally as `self.radius_of_curvature` in metres
- Spherical-cap subdivision still builds with rim at z=0 then shifts z by ±sag
  (`_shift_frames_z`) so the apex lands at z=0

## Mono-Element vs Multi-Element

`compute_delays()` and `compute_apodization()` = element-level beamforming
(linear, convex, matrix arrays).

For mono-element (all circular types):
- `compute_delays()` → ignored with warning (entire surface acts simultaneously)
- `compute_apodization()` → uniform weights with warning
- **Patch-wise apodization**: `patch_apodization` on every transducer — `(n_sub_patches,)`, `(n_elements, M)` or `w(x_mm, y_mm)` of patch offset in the array frame; multiplied with `apodization[element]` in `compute_sub_elem_attributes` (no hsir change). Fingerprinted in RF checkpoints only when non-uniform (old folders keep resuming).
- Geometric focusing = physical curvature, not electronic delays

## Surface Subdivision Methods

Two tilers in `utilities/surface_subdivision.py`: `subdivide_cartesian` (any C1
surface on a cartesian (u,v) grid — flat/mildly-curved/single-axis; warns on shear)
and `subdivide_radial` (any axisymmetric `z(r)` on polar rings — no shear, exact
rim; warns when the meridian under-resolves the curvature). `RadialProfileTransducer`
wraps `subdivide_radial` for an arbitrary `z(r)` cap, pinning `max z(r)` to z=0.

**ConcaveCircular / ConvexCircular** — `method` parameter:
- `"cartesian"` (default): arc-length reparameterised grid (`subdivide_cartesian`)
- `"radial"`: ring-based tiling (`subdivide_radial`), preferred at high curvature or hemispheres

**Shared parameters** (all 4 circular types):
- `ratio_big_patches` (0-1, default 0.85): inner ring refinement (radial) or border
  refinement zone (cartesian/flat)
- `refine_factor` (int, default 3): sub-rings (radial) or subdivision factor (cartesian)

**Overlap warnings**: radial warns if the meridian turns > 15°/ring; cartesian warns
on tangent shear > 5° and if coverage > 102%.

**`normalize_patch_size`** (bool, default False): sets wu/wv to arc-length step ignoring
Jacobian stretch. Produces uniform patches. Critical for hemispheres (Jacobian diverges
at rim). Available on ConcaveCircular and ConvexCircular (cartesian only).

**ConvexCircular cartesian**: uses arc-length reparameterization (`x = R*sin(sx/R)`)
matching ConcaveCircular. Previous direct `(x,y)` caused Jacobian → infinity near rim.

Removed params: `center_refine`, `border_refine`, `filled_radius_with_big_patches`,
`subdivision_method`.

## Adding New Transducer Type

1. Inherit from `TransducerBase`
2. Implement `_compute_element_centers()` — element positions
3. Implement `_build_subdivisions()` — rectangular patches
4. Export in `src/esdiva/transducers/__init__.py`

Design for generalization — backward compatibility matters since new transducers
will be added over time.

## Lazy Geometry

`TransducerBase` uses lazy-loaded properties for element centers, patch vertices.
Computation deferred until first access.

## Unit Convention

User-facing APIs: millimeters (`_mm` suffix).
Internal computation: SI units (meters, seconds).

## Lenses, RCA, pose

**`src/esdiva/transducers/`** — Transducer geometry. Under active development; prioritize generalization, keep backward compatibility. Elevation lenses on linear/convex/RCA arrays are any profile `z(y)` (`elevation_profile_mm`, one tiler `geometry_utils.elevation_profile_quads`; `elevation_radius_mm` = circular case; single element = `ElevationProfileTransducer`). `RowColumnAddressedTransducer` = one matrix (`.matrix`) wired by columns and rows (`.columns`, `.rows`, linear-array API).

### Transducer State
Each transducer stores geometry (element centers, patch subdivisions, normals),
beamforming (delays in s, apodization dimensionless), and configuration (frequency,
element dims). Delays/apodization recompute for new focal points without recreating
the transducer. `transform(T_matrix)` (4×4 homogeneous, translation in mm)
rigidly moves ALL computed geometry — quads, patch frames, element centers — so
simulation and visualization both follow; simulators snapshot geometry at
construction, so call `sim.set("transducer"/"tx"/"rx", t)` after transforming
(`clean()` reverts to the canonical pose). `aim(position_mm, target_mm, roll_deg)`
is the friendly `transform`: place the aperture and point its +z axis at a target.
See `.claude/rules/transducers.md`
for mono vs multi-element, `focus_mm`, z-convention, subdivision methods.
