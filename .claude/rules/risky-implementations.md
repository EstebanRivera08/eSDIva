---
paths:
  - "src/esdiva/**"
---

# Risky Implementations — bugs not to reintroduce

Past bugs that passed the test suite or looked physically plausible. Each entry says
why the code is the way it is and which test guards it. Loaded when editing
`src/esdiva/`; the one-line checklist is in `CLAUDE.md` § Key Gotchas.

### 0. Elevation-Lens Sag — Signed, and SUBTRACTED from `t0`

`ReceptionBase._finalize` applies `t0 -= (tx.elevation_lens_sag + rx.elevation_lens_sag)/c`.

**Why subtract.** A beamformer measures depth from the `z = 0` element-centre plane, but
the radiating surface is displaced from it: a concave lens recesses its centre by one
sagitta, so every path is LONGER and the echo arrives LATE; a convex lens protrudes, so
paths are SHORTER. `elevation_lens_sag` carries the sign, so one formula covers concave,
convex and flat (`sag = 0`, a no-op).

**Why it is dangerous.** A sign error here distorts nothing — sharp PSF, correct speckle,
healthy contrast — it only displaces the image bodily by `2·sag`, which reads as a
calibration error. It shipped inverted until 2026-09-11 and the full suite passed.
Measured (4 mm aperture, R = 12 mm, sag 168 µm, target at 12 mm): `+=` → 12.335 mm,
term removed → 12.165 mm, `-=` → 11.995 mm (±0.01 grid floor). Depth-independent,
unchanged from `no_sub_y` 2 → 10. Guard:
`tests/unit/test_psimulation/test_lens_time_origin.py`, which also asserts its own
tolerance is tighter than `2·sag`.

**`elevation_radius_mm` is a RADIUS OF CURVATURE, not a focal depth.** The rim is the
`z = 0` datum, so the arc's centre of curvature — the true line focus, every patch
exactly `|R|` away (spread < 1 nm) — sits one sagitta shallower. Use the
`elevation_focus_depth_mm` property; `inf` for flat, negative (virtual) for convex.

**Emission has no sag term and needs none** — its `t0` is a physical origin, not a
beamforming reference, so the curved geometry already accounts for itself. Verified: a
lens shifts the measured field onset +88.0 ns against +88.5 ns predicted.

### 1. SDI Tail Artifact — float32 Cumsum Cancellation

**Location**: the inline double cumsum in `compute_parallelized_sir_optimized`
(`sir_temporal.py`).

d2h events are large in magnitude. At that scale the float32 ULP is coarse: when large positive/negative corner events cancel, the residual is ±1 ULP, not the true value. This leaves a DC offset in dh that becomes a linear ramp in h after the double cumsum.

**Mitigation**: float64 accumulator + float32 write-back in the cumsum (the kernel runs a float64 scalar `acc`/`acc2` and writes back to the float32 `d2h`/`h_out`); the delta placement in `_place_sir_sdi_deltas` also casts each split write with `np.float32(...)` before the `+=`, matching that rounding:
```python
acc = 0.0                       # MANDATORY float64 accumulator
acc += d2h[p, k]                # accumulate in float64
d2h[p, k] = acc                 # write back float32 (d2h is float32)
```

**Residual after fix**: ~0.004% of SIR peak — physically negligible but breaks exact comparison.
**Test tolerance**: `rtol=0.005, atol=0.005 × peak` for all SIR comparisons.

### 2. All-patches SIR ≠ Σ per-element SIR — Float32 Non-Associativity

Building the SIR over all patches at once vs grouping patches by element and summing (the per-element path in `Emission`/`Reception`) accumulates in different orders. Float32 addition is not associative, so the two differ by up to ~1 ULP of the event magnitude; after the cumsum this is a persistent small constant offset in the tail.

**Impact**: relative error ~5e-8. Physically zero. Never compare with atol=0.

### 3. PE SDI On-Axis Lag Must Be 0

The pulse-echo event of a (TX corner, RX corner) pair occurs at the combined time
`t_e + t_r`. Both PE-SDI forms reference it to `pe_t0 = tx_t0 + rx_t0`: `spectral` puts a
phasor at each corner time and multiplies the TX and RX spectra (phases add), `paired`
splats `w = I⁴ v_pe` at the combined corner sum. Because `pe_t0 = tx_t0 + rx_t0`, the
combined onset matches the FST `h_tx ⊛ h_rx` onset exactly — **no extra sample shift**.

**History**: an earlier kernel added a +2-sample shift (derived on the wrong premise that
single-SDI added +1 per side), placing the SDI methods 2 samples late vs
`method="fst"|"sdi"` (= 20 ns at 100 MHz). Removing it made the on-axis lag
of FST vs PE-SDI 0 (Emission and `Reception(method="sdi")` were already lag-0).

**Test gap**: the peak-ratio and correlation checks used at the time are lag-insensitive
and did **not** catch the 2-sample shift. The guard is now
`tests/unit/test_psimulation/test_method_agreement.py`: peak difference and sample-wise
RMS < 1 % at identical `t0`, which a 2-sample shift fails.

### 4. Attenuation Dispersion Referenced at f0 (fixed 2026-09-13)

`tan(y*pi/2)` diverges as y→1. The y≠1 phase must carry the `−|f|·f0^(y−1)` reference
term, otherwise `c` is the phase speed at f→0 and the arrival at `fc` diverges as y→1
(the old "cannot test continuity" symptom: −374 ns instead of −34 ns over 5 cm at
y=1.1). The y=1 phase is `+j(2α/π)f·ln(f/f0)d`, the y→1 limit — it was sign-flipped
(negative dispersion on the default `freq_power=1`). Tests pin high-f-first, continuity
across y=1 and zero dispersion phase at f0. The numba twin must match; clear the numba
cache after editing it (inlined into the spectral kernels).

### 5. Global vs Per-Element Excitation Consistency

A global drive `(L,)` and a per-element drive `(L, E)` take different paths: global builds
one SIR for the whole aperture (Emission: a single group; Reception: one combined `h_tx`),
per-element folds each element's pulse into its own partial SIR. A uniform `(L, E)` drive
must reproduce the global result.

**History**: an earlier version computed the global SDI `dh` once and the per-element `dh`
separately; their different float32 cumsums left 6144-magnitude constant offsets that
propagated through the FFT convolution, giving 150× relative differences near zero
crossings. Guard: `tests/unit/test_psimulation/test_emission.py::test_uniform_per_element_matches_global`.

### 6. Numba Cache Staleness

After editing Numba kernels, `.nbi`/`.nbc` cache files may retain old compiled versions. Symptom: fix "has no effect." Inlined helpers from other modules do not invalidate the caller's cache, so clear the whole package:
```powershell
Get-ChildItem -Path src\esdiva -Recurse -Include *.nbi,*.nbc | Remove-Item -Force
```

### 7. Emission Scale: Continuous H, No Hidden fs (fixed 2026-09-13)

The discrete convolution `Σ h[n]·v'[m−n]` lacks the `dt` of the continuous integral, so
the old emission output was `fs` × pascals (1e8× at 100 MHz) and changed with `fs`.
`_sir_spectrum` now returns the continuous `H(ω)` (spectral closed form, temporal
`dt·rfft(h)`), making `irfft(H·jω·DFT(v))` the pressure in Pa; monochromatic is
`ρ·ωc·|H(ωc)|`. Guarded by the Rayleigh far-field test (amplitude within 1–3 %, signed).
Related fixes the same day: transient output was `abs(irfft)` (rectified) and
`exc ⊛ ir` was truncated to `len(exc)` (56 % energy lost).

### 8. Emission `method=None` Picks by Measurement, Not by Feature

With `method=None`, `Emission.__call__` uses `"spectral"` when the run is monochromatic or
needs per-element groups (a per-element `(L, E)` drive in transient mode, or attenuation
with `fast_attenuation=False`), and `"temporal"` otherwise — including attenuated runs
with the default `fast_attenuation=True`, a transfer function or a soft baffle, where each
extra factor is one multiply per bin either way. Measured (64-el array, 12.5k points,
2026-09-13): spectral 2× faster monochromatic and 2.3× with per-element groups (one FFT
for all elements vs one per element); temporal 1.3–2.5× faster for single-group
transients. Explicit `method=` always wins. Re-measure before changing the rule.
