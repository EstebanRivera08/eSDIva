# eSDIva Architecture & Internals

Deep reference for understanding eSDIva's internals — for contributors and anyone
who wants to know *how* the engine works, plus agents editing core code. The
operational quickstart and physics context live in `CLAUDE.md`. User-facing
conceptual guides live in `docs/` (Zensical site).

Sections:
1. [Full API Reference](#full-api-reference) — Emission & Reception parameters, all modes
2. [Common Modifications](#common-modifications) — extending transducers, SIR, plotting
3. [Emission Workflow](#emission-workflow) — mode decision tree, per-mode breakdown
4. [Reception Workflow](#reception-workflow) — data flow, sequence_rf, synthetic_aperture_rf
5. [Field II Correspondence](#field-ii-correspondence) — API mapping table
6. [Performance Bottlenecks](#performance-bottlenecks) — benchmarks, memory architecture
7. [Risky Implementations](#risky-implementations) — physics/math validation hazards

---

## Full API Reference

### Emission

`Emission` is the primary simulation class. `eSDIva` is a deprecated alias
(emits `DeprecationWarning`, defaults `monochromatic=True` for backward compat).

```python
from esdiva.emission import Emission

# Mode 1 — Monochromatic: |P(r, fc)| = ρ·ωc·|H(r, ωc)| (Pa per 1 m/s) at exactly fc
sim = Emission(tx, monochromatic=True)
p, coords = sim(field_points)   # method=None → measured-fastest SIR source
# p.shape = (Nx, Ny, Nz), coords = {"x": ..., "y": ..., "z": ...}

# Mode 2 — Pulsed transient (raw SIR, no excitation)
sim = Emission(tx)
p, coords = sim(field_points)
# p.shape = (Nt, Nx, Ny, Nz), coords includes "t0", "dt"

# Mode 3 — Global excitation (same pulse for all elements)
import numpy as np
f_s = 200e6
fc = 5e6
t_exc = np.arange(0, 2 / fc, 1 / f_s)
excitation = np.sin(2 * np.pi * fc * t_exc)
sim = Emission(tx, fs=f_s, excitation=excitation)
p, coords = sim(field_points)

# Mode 4 — Per-element excitation (shape (L, E))
exc_per_elem = np.stack([excitation * w for w in weights], axis=1)  # (L, E)
sim = Emission(tx, fs=f_s, excitation=exc_per_elem)
p, coords = sim(field_points)
```

**Constructor parameters** (keyword-only after transducer):
- `c=1540.0` — speed of sound (m/s)
- `rho=1.0` — medium density (kg/m³)
- `fs=200e6` — sampling frequency (Hz)
- `alpha0=None` — attenuation in dB/(MHz^y·cm). `None` = no attenuation.
- `freq_power=1.0` — power-law exponent y
- `excitation=None` — `None` / `(L,)` / `(L, E)` float32 array
- `transfer_function=None` — callable `TF(freq) -> array`, multiplied in the frequency
  domain in every mode (at `fc` in monochromatic mode)
- `monochromatic=False` — if True, return the pressure amplitude at exactly `fc`
- `fast_attenuation=True` — attenuation path origin: transducer centre (`True`) or each
  element's centre (`False`)
- `method=None` — SIR source: `"spectral"` (closed-form `H(ω)`), `"temporal"` (= `"sdi"`),
  `"fst"`, `"auto"` (sampled `h(t)` → FFT); `None` = measured fastest (spectral for
  monochromatic and per-element cases, temporal otherwise). Per-call override `sim(fp, method=)`.
- `verbose=True`

**One pipeline.** `P = Σ_groups H_g(ω) · D_g(ω) · H_att,g · TF`, groups = the whole
aperture (TX-centre attenuation) or one per element (per-element drive `D_g =
jω·DFT(v_g)` or per-element attenuation). `H` is continuous (spectral: closed form;
temporal: `dt·rfft(h)`), so `irfft` gives **signed pressure in Pa** independent of `fs`
(raw SIR: `D = fs` → `h(t)`). Points are processed in depth bins of ~1500 points, each on
a short window snapped onto the global time lattice (`SimulationBase._snap_to_lattice`).

**Reconstruct time vector**: `t = coords["t0"] + np.arange(p.shape[0]) * coords["dt"]`

**Runtime update**:
```python
sim.set("alpha0", 0.5)        # enable attenuation
sim.set("excitation", pulse)  # change excitation
sim.set("monochromatic", True)
```

**Return convention**: `Emission.__call__` always returns `(pressure, coords)`.
All modes scale pressure by `rho` (unified exit path). Transient output is signed
(compression > 0); monochromatic output is an amplitude.
- `coords` keys `"x"`, `"y"`, `"z"` for structured grid (dict input); also
  `"t0"`, `"dt"` for transient modes.
- Structured grid: Monochromatic `p.shape = (Nx, Ny, Nz)`,
  Transient `p.shape = (Nt, Nx, Ny, Nz)`.
- Raw point array input: Monochromatic `p.shape = (N_points,)`,
  Transient `p.shape = (Nt, N_points)`.

**Time alignment** for multiple transient simulations:
```python
from esdiva.utilities import align_to_common_time
pxz, cxz = sim(plane_xz_dict)
pyz, cyz = sim(plane_yz_dict)
# Default: pads shorter fields with zeros to cover full time range
common_t, [pxz_a, pyz_a] = align_to_common_time([(pxz, cxz), (pyz, cyz)])
# Truncate to overlapping interval only
common_t, [pxz_a, pyz_a] = align_to_common_time(
    [(pxz, cxz), (pyz, cyz)], align_to_shorter=True
)
```

### Reception (Pulse-Echo RF Simulation)

One public reception class, `Reception`, with `ReceptionConventional` as its
sampled-convolution backend. `Reception` selects the formulation via `method=`
(default `None` = measured-fastest per call: `temporal` for a lossless single-drive summed
RF, `spectral` when a frequency transfer function is unavoidable — attenuation, per-element
drive, or the `per_scatterer` PSF):
  - `spectral` — the two-way spectrum `fs·H_TX·H_RX` from the closed-form SIR
    spectrum (`hsir.compute_h_sir_spectrum`: per patch area × two sincs × delay phasor;
    **no forward FFT, no I⁴, no dt clamp**), evaluated on the in-band bins only. Cost
    ~`O(P·(M_tx+M_rx)·N_band)` — **linear in patch count**, exact. Per-element TX drives
    enter as `H_TX = Σ_t DFT(e_t)·H_TX,t`; attenuation per (scatterer, RX element) round
    trip. `compute_twoway_spectrum_summed` fuses TX×RX over scatterers for the summed RF.
    Fastest with attenuation or per-element drives (64 el, 20k scatterers: 52×
    per-element, 105× attenuated vs the conventional FFT path).
  - `temporal` (= `sdi`) / `fst` / `auto` — sampled two-way convolution `h_pe = h_tx ⊛ h_rx`,
    delegated to `ReceptionConventional`. The string is its SIR-sampling kernel (`fst`
    fully samples each trapezoid, `sdi` places sparse corner deltas, `auto` chooses per
    patch). Lossless single-drive runs use time-domain placement
    (`hsir.place_twoway_rf`): `h_tx` is sampled once with its per-scatterer support; per
    (RX channel × scatterer chunk) tile, each channel's `h_rx` is sampled over its own short
    support into a reused buffer, `a_p·h_tx ⊛ h_rx` is added at the echo's start sample
    into a float64 row, and the shared pulse `exc ⊛ ir_tx ⊛ ir_rx` is convolved once per
    channel. Cost ~`O(E·P·(M_rx + n_tx·n_rx))`, independent of depth. Measured 2026-11-13
    (i7-13700H): LinearArrayExample 128 el, 100k scatterers 26.7 s (former dense-RX-SIR version) →
    3.9 s, spectral 89 s; 64 el deep focus 0.88 s vs spectral 1.77 s; Zeus 55×55, 1k
    scatterers 58.9 → 5.0 s. Attenuation, per-element drives and `per_scatterer=True`
    keep the full-window FFT convolution.
  - `ReceptionPaired` (separate class in `reception/paired.py`; `method="paired"` raises)
    — **pedagogic reference only** (warns on construction): forms the two-way delta train
    `Δδ_pe = D²h_tx ⊛ D²h_rx` over all TX/RX patch pairs (16 corner events per pair,
    **no cumsum, no FFT**), pushing the four integrations onto the drive once
    (`w = I⁴ v_pe`) and splatting a shifted, scaled copy of `w` per corner event. Cost
    ~`O(P·M_tx·M_rx·len(w))` — **quadratic in patch count** (`hsir/sir_paired.py`).
    Rigid baffle only, no attenuation, no per-element drives.

All give the same RF (corr ~1.0); the choice trades speed only.

**Public API** (axis order `[emission, reception, Nt]` — channels before time;
`coords["t0"]` beam-axis referenced). The pulse-echo signal physically carries the
3rd derivative of the excitation (`v_pe = ρ₀/2c₀² · E_m ⊛ ∂³v/∂t³`), but in practice
that ∂³ is baked into the band-limited excitation + impulse responses
(`∝ e ⊛ h_e ⊛ h_r`), so no method applies an explicit extra ∂/∂t. Field II uses the
same convention (`calc_scat` ≡ `calc_hhp` for a point), so all methods coincide with
it:
| Method | Field II | Output |
|--------|----------|--------|
| `pulse_echo_rf(pts, amp)` = `__call__` | `calc_scat`/`calc_hhp` | `(Erx, Nt)` summed · `(P, Erx, Nt)` `per_scatterer` (PSF) |
| `sequence_rf(pts, amp, events)` | — | `(Nev, Erx, Nt)` (PW/DW emission basis) |
| `synthetic_aperture_rf(pts, amp)` | `calc_scat_all` | `(Ntx_grp, Erx, Nt)` decimated (per-element/group DW basis) |
| `scan_focusline(focus_mm, pts, amp)` | `calc_scat` (beamformed) | `(Nt,)` one focused scan-line envelope |

`pulse_echo_rf` is the core engine; `sequence_rf` loops it; `synthetic_aperture_rf`
= sequence with auto per-element/group events (zero delay, unit apod) + anti-aliased
decimation + size guard; `scan_focusline` recomputes TX **and** RX focus/apod (RX
mirrors TX by default; `rx_FoverD`/`rx_apodization_type` override) then beamforms on
receive INSIDE the SIR kernel (`focused_sum=True`: all RX patches summed in one
`compute_twoway_spectrum_summed`/`compute_h_sir` call → one FFT pair, no external DAS).
These shared
methods plus all common state (`set`, patch extraction, validation) live in
`ReceptionBase` (`reception/base.py`); each subclass adds only its constructor,
time-grid helper, `_compute_rf_inner`, and the convention wrappers.

The physical ∂³ is carried by the exc/IR chain (`v_pe ∝ e ⊛ h_e ⊛ h_r`), so no method
adds it. The `temporal`/`fst`/`sdi`/`auto` (conventional) methods build `h_tx ⊛ h_rx` by
FFT directly; `spectral` multiplies the closed-form `H_TX·H_RX` (`rfft(h[n]) ≈ fs·H`, so
`fs·H_TX·H_RX` equals the conventional `dt·DFT(h_tx)·DFT(h_rx)`); `ReceptionPaired`
recovers the same two-way SIR from the corner-delta train via `I⁴ = ÷(jω)⁴`. All equal
`v_pe ⊛ (h_tx ⊛ h_rx)` and match Field II corr≈1.0000 at the RF level (per-element RF
verified 0.997 vs `calc_scat_multi`).

```python
from esdiva.reception import Reception

tx = LinearArrayTransducer(...)
tx.impulse_response = ir_pulse
tx.excitation = excitation_pulse
rx = tx.copy()
rx.impulse_response = ir_pulse
sim = Reception(tx, rx, fs=200e6, c=1540)   # default method=None: fastest per run

scatterer_pos = np.array([[0, 0, 30], [1, 0, 35]])  # mm
scatterer_amp = np.array([1.0, 0.5])

# Core pulse-echo RF.  sim(...) == sim.pulse_echo_rf(...).
rf, coords = sim.pulse_echo_rf(scatterer_pos, scatterer_amp)
# rf.shape = (E_rx, Nt), coords = {"t0": float, "dt": float}
psf, coords = sim.pulse_echo_rf(scatterer_pos, per_scatterer=True)  # (P, E_rx, Nt)

# Sweep emission basis (PW/DW events)
tx_events = [{"delays": d1, "apodization": a1}, {"delays": d2, "apodization": a2}]
rf_multi, coords = sim.sequence_rf(scatterer_pos, scatterer_amp, tx_events)  # (Nev,Erx,Nt)

# Synthetic aperture / FMC (per-element diverging-wave basis)
rf_sa, coords = sim.synthetic_aperture_rf(scatterer_pos, scatterer_amp)  # (Ntx,Erx,Nt)

# One conventional focused scan line (loop focus_mm to build a B-mode)
env, coords = sim.scan_focusline([0, 0, 30], scatterer_pos, scatterer_amp,
                                 FoverD=2.0, apodization_type="hanning")  # (Nt,)
```

**Constructor parameters** (keyword-only after tx, rx):
- `c=1540.0` — speed of sound (m/s)
- `rho=1.0` — medium density (kg/m^3)
- `fs=200e6` — sampling frequency (Hz)
- `alpha0=None` — attenuation in dB/(MHz^y·cm)
- `freq_power=1.0` — power-law exponent y
- `excitation=None` — TX excitation `(L,)` or per-element `(L, E)` float32 (or uses `tx.excitation`)
- `method=None` (`Reception`) — `None` (auto: fastest per call) / `spectral` / `temporal` / `fst` / `sdi` / `auto`
- `n_depth_bins="auto"` — depth bins for the summed-RF fast path (`"auto"` or int; `1` disables)
- `verbose=True`

**Key differences from Emission**:
- Takes separate TX and RX transducers
- `spectral` multiplies closed-form SIR spectra (`compute_h_sir_spectrum` per element for the PSF, `compute_twoway_spectrum_summed` for the summed RF)
- `temporal`/`fst`/`sdi`/`auto` build `h_tx ⊛ h_rx` by conventional FFT convolution via `ReceptionConventional` (no explicit extra ∂/∂t — exc/IR carry the physical derivatives)
- Returns per-element RF data `(Erx, Nt)`, not spatial pressure fields
- Scatterer positions instead of field grid

### Visualization

```python
from esdiva.plotting import plot2D_pressure_slices
# works for both monochromatic (3D) and transient (4D) pressure fields
plot2D_pressure_slices(p, coords=coords, db_scale=True, vmin=-40)
# or explicit: plot2D_pressure_slices(p, x=coords["x"], y=coords["y"], z=coords["z"])
```

**Transient plane plotting** accepts three input formats:
```python
from esdiva.plotting import plot2D_transient_slices

# Format 1: old dict (backward compatible)
plot2D_transient_slices({"xz": pxz_a, "yz": pyz_a}, coords=coords)

# Format 2: list of dicts with translation (new primary format)
plot2D_transient_slices([
    {"plane": "xz", "data": pxz_a, "translation": (0, 5.0, 0)},
    {"plane": "yz", "data": pyz_a, "translation": (0, 0, 0)},
], coords=coords)

# Format 3: full 4D volume (slices extracted at center)
plot2D_transient_slices(p_4d, coords=coords)
```

---

## Common Modifications

**Adding a New Transducer Type**:
1. Create new class inheriting from `TransducerBase` in appropriate file
2. Implement `_compute_element_centers()` to define element positions
3. Implement `_build_subdivisions()` to generate rectangular patches
4. Export in `src/esdiva/transducers/__init__.py`

**Importing Field II Transducer Geometry**:
- `FieldIITransducer` (`src/esdiva/transducers/fieldii_compat.py`) — transducer built from raw patches
- `from_fieldii_xdc_data(data)` — parse MATLAB `xdc_get(Th,'all')` struct → `FieldIITransducer`
- `from_fieldii_rect_data(rect)` — 26-row `xdc_get(Th,'rect')` matrix → `FieldIITransducer` (corners re-ordered to eSDIva's u/v quad convention from geometry alone, robust to Field II's perimeter corner ordering)
- `from_fieldii_patch_arrays(centres, u, v, hw, hh)` — explicit patch arrays → `FieldIITransducer`
- Treats each Field II mathematical element as one eSDIva element (n_elements = N_patches)
- For monostatic reception, sum RF channels after simulation (all channels belong to the single aperture)
- Scale convention: eSDIva uses `rho/(2c²)`, Field II uses `rho/2`. Raw amplitude differs by `c²≈2.37e6`. Normalised PSF unaffected.

**Modifying SIR Computation**:
- Core implementation: `src/esdiva/hsir/sir_temporal.py`
- Uses Numba JIT compilation for performance
- Parallelized over field points (not patches)

**Adding Visualization Methods**:
- Plane metadata & parsing: `src/esdiva/plotting/plane_utils.py` (`PLANE_META`, `PlaneSpec`, `parse_planes`)
- 2D/Matplotlib: Add to `src/esdiva/plotting/plotting2D.py`
- 3D/PyVista helpers: Add to `src/esdiva/plotting/plotting_pyvista.py`
- 3D/PyVista high-level: Add to `src/esdiva/plotting/plotting3D.py`
- Export new functions from `src/esdiva/plotting/__init__.py`

**Save/Export Convention** (defined in `src/esdiva/plotting/export_utils.py`):
- `save_path` = **always a directory** (or `None` to skip saving)
- `file_name` = **always includes extension** (e.g. `"field.png"`, `"slices.mp4"`)
- Use helpers: `save_matplotlib_animation`, `save_pyvista_screenshot`, `save_pyvista_movie`
- Directory creation handled by helpers via `_resolve_export_path`, not by callers

---

## Emission Workflow

### One pipeline, two SIR sources

```
Emission.__call__(field_points_mm, method=None)
    groups   = whole aperture (TX-centre attenuation origin)
             | one per element  if per-element drive (L, E) or fast_attenuation=False
    method   = explicit, else spectral if monochromatic or per-element groups, else temporal
    for each depth bin (~1500 points, window snapped to the global lattice):
        H_g(ω) = compute_h_sir_spectrum(...)            # spectral: closed form
               | dt · rfft(compute_h_sir(...))          # temporal: sampled h(t) → FFT
        monochromatic: |P| = ρ·ωc·|Σ_g H_g(ωc)·H_att,g(fc)·TF(fc)|
        transient:      p  = ρ·irfft(Σ_g H_g · D_g · H_att,g · TF)
                        D_g = jω·DFT(exc_g ⊛ ir)   (raw SIR: D = fs → h(t))
```

- `H` is the continuous spectrum, so transient `p` is signed and in pascals, independent
  of `fs` (Rayleigh test). Spectral evaluates only the in-band bins of `max_g |D_g·TF|`.
- Soft baffle: `cosθ = max(0, n·u)` per patch in both kernels (`soft_baffle=`).
- Attenuation is post-hoc (`causal_attenuation_tf`, referenced at `fc`), never in a kernel.
- Measured defaults (64 el, 12.5k pts): spectral 2× monochromatic, 2.3× per-element;
  temporal 1.3–2.5× for single-group transients.

---

## Reception Workflow

### Data Flow

```
spectral, per RX element e_rx:
  fs · H_TX(ω) · H_RX,e(ω) on the in-band bins   ← closed-form SIR spectra, NO forward FFT
     H_TX = Σ_t DFT(e_t)·H_TX,t   (one row for a global drive)
     (compute_twoway_spectrum_summed fuses TX×RX, summing over scatterers in one pass;
      H_att on the round trip TX centre → scatterer → RX element centre)
  × FFT(ir_tx) × FFT(ir_rx)
  IFFT (band-limited) → rf[:, e_rx];  scale ρ / (2c²)

temporal/fst/sdi/auto: sample h_tx, h_rx and FFT-convolve (ReceptionConventional).
ReceptionPaired:       splat w = I⁴ v_pe per corner event (sir_paired; no FFT, no cumsum).
```

- IR_tx, IR_rx, V precomputed once; only the RX spectrum `H_RX` varies per RX element.
- When IR is None, corresponding FFT term = 1 (identity).
- Attenuation distance: two-path model `d_total(s, e) = |r_s - r_tx_center| + |r_s - r_rx_e|`.
- Memory: O(P × nfft) per RX element iteration — E_rx-independent.

### Pulse-Echo Post-Processing & Depth Binning

This is why `ReceptionConventional` (the `fst`/`sdi`/`auto` backend) is fast. After the SIR kernels run (which are
*not* the bottleneck — ~6% of runtime), the work is the per-element convolution
`h_pe = h_tx ⊛ h_rx`, done by FFT. Three layers cut its cost:

**1. Sum scatterers before the IFFT.** The recorded RF sums over scatterers, and the
excitation/IR filters `F` are the same for all of them. By linearity
`Σ_p a_p · irfft(H_p · F) = irfft((Σ_p a_p H_p) · F)`, so the per-element loop does
**one IFFT per element**, not one per scatterer. (`per_scatterer=True` keeps each
scatterer, so it skips this.)

**2. float32 FFTs.** The SIR is float32; FFTing in float32 → complex64 halves the
dominant forward-FFT cost vs float64, with no meaningful accuracy loss.

**3. Depth binning (`_fast_rf_binned`, `_auto_depth_bins`).** `nfft` is set by the
time grid, which spans the *whole* scatterer cloud — so a scatterer at the focus
(short SIR, ~200 samples) is padded to the same `nfft` as the farthest one (~2048).
Fix: sort scatterers by depth and split into bins. Each bin spans a narrow depth
range → short time grid → small `nfft`. Scatterers are still summed in frequency
within a bin (layer 1), so it stays one IFFT per element per bin.

Bins share **one sample lattice**: each bin's grid starts at `t0_global + n0·dt`
(`_lattice_grid`), so every bin's per-element result drops into the global RF buffer
at the exact integer sample offset `n0` — no interpolation, no sub-sample drift.
(Skip this and the bins misalign by a fraction of a sample, giving ~25% error.)

**Choosing the bin count** (`_auto_depth_bins`) balances two effects:
- *Grid length*: more bins → shorter grids → smaller `nfft`. Diminishing once a bin
  is as short as a single scatterer's SIR (≈ arrival_spread / 128 bins).
- *Cache*: each bin's `H_tx`/`H_rx` FFT batch is reused across all RX elements; when
  it fits in CPU cache the element loop is much faster. That caps the bin size at
  ≈ `_SCATTERERS_PER_BIN` (~200) scatterers/bin — the dominant effect at high
  `N_scat`. The auto rule is `n_bins ≈ max(spread/128, P/200)`, ≥128 scatterers/bin.

Override with the `n_depth_bins` constructor arg (or `sim.set("n_depth_bins", N)`)
to tune for a different CPU or `N_scat ≫ 10⁴`. The optimum is machine-dependent but
broad; binning off (`n_depth_bins=1`) recovers the single-grid path.

Result (LinearArrayExample linear, E=128, M=1280, vs Field II `calc_scat_multi` time): N=100
1.1×, N=1000 2.0×, N=10⁴ 2.1×. The 3 layers preserve the RF to ~4e-4 (binned vs
unbinned) — within float/grid-snap tolerance. Attenuation, `per_scatterer`, and
`focused_sum` keep the non-binned path (which is why the conventional path is 52–105× slower
than spectral with per-element drives or attenuation). Spectral reception has its own
depth binning (short windows → fewer in-band bins).

### sequence_rf

**The recommended entry point for phantom studies, static or moving.** The same RF
is reachable by looping `pulse_echo_rf` by hand (identical physics), but only
`sequence_rf` carries the operational guarantees: on-disk checkpointing that lets a
killed run resume, the config fingerprint that refuses to mix incompatible data,
`checkpoint_chunks=` for bounding loss inside one event, and `t0_per_event` gathered
for the beamformer. Use `pulse_echo_rf` for a single acquisition or a PSF map.

Loop over TX events (different delays/apodization per event), call `pulse_echo_rf`
each time. Returns `(N_events, Erx, Nt)`. TX state restored after all events.
Warns + suggests `downsampling=` if the output would be large.
`out_path=` checkpoints every event to an `RFDataset` folder (crash-safe,
resumable, refuses a changed config); `checkpoint_chunks=N` additionally splits
each event into N scatterer chunks checkpointed separately — four zero-amplitude
grid-sentinel points pin one time grid per event so the chunk RFs sum exactly.
`pulse_echo_rf` accepts the same `out_path=`/`checkpoint_chunks=` (wraps its
current TX focus into a one-event sequence so the fingerprint covers it).

**Moving scatterers.** `scatterer_positions_mm` also accepts `(N_events, N_scat, 3)`
— one cloud per emission — and `amplitudes` `(N_events, N_scat)`; `ndim`
disambiguates, so the static call is unchanged. This is the flow/Doppler/speckle-
decorrelation path: the user supplies the trajectory (eSDIva has no slow-time clock),
e.g. `pos0[None] + v_mm_s[None] * (np.arange(n_ev)/prf)[:, None, None]`. The
scatterer count is fixed across the sequence, so a zero amplitude retires a scatterer
that has left the region of interest. The checkpoint fingerprint hashes positions by
value, so two flows cannot be mixed in one store, and the grid sentinels are
recomputed per event (a moved cloud moves the near/far extremes that pin the time
grid). Scatterers are frozen *within* one emission: the RF carries the inter-emission
phase shift a Doppler estimator reads, not an intra-pulse frequency shift — the same
modelling boundary as Field II's flow approach. See `examples/advanced/03_flow_doppler/`.

### synthetic_aperture_rf (Full Matrix Capture / synthetic aperture)

Each TX element/group fires flat (zero delay, unit apod — overrides TX state), all
RX receive. Returns `(Ntx_grp, Erx, Nt)`, anti-aliased-decimated (`decimation=10`
default). `tx_groups` = `"element"` (FMC) / `int N` (sub-aperture) / custom groups.
Delegates to `sequence_rf` (one event per group), so it shares its checkpointing:
`out_path=` is an `RFDataset` folder (one compressed file per group, resumable;
no longer a raw `.npy` memmap) and `checkpoint_chunks=` works per group. It also
shares the moving-scatterer path: `(N_groups, N_scat, 3)` gives each transmit group
its own cloud, the motion artefact of a slow full-matrix capture. In-RAM
runs estimate the output size first and show a 10 s abortable countdown.

### scan_focusline

One conventional focused scan line: recompute TX focus+apod from `focus_mm`,
`pulse_echo_rf`, DAS, Hilbert envelope. Returns `(Nt,)`; loop `focus_mm` for a B-mode.

---

## Imaging Simulation Recipe (phantom / sequence studies)

Distilled from the `examples/advanced/02_3d_phantom_volume/` case study (its `README.md` "Design notes &
pitfalls" holds the measured evidence). Follow this order when designing any pulse-echo imaging
simulation; each rule below cost at least one wasted multi-hour acquisition.

### 1. Signal chain — set the impulse responses, always

A physical probe band-passes twice: `e ⊛ h_e ⊛ h_r` (drive ⊛ TX piezo IR ⊛ RX piezo
IR). Set `tx.impulse_response` **and** `rx.impulse_response` (a 2-cycle burst at fc
is a good default) and keep the drive `excitation` short/bare. Skipping the IRs
simulates ideally broadband elements: the low-frequency tails of the *aperture*
(diffraction) impulse responses dominate the received spectrum — centroid drops
(measured 3.0 → 1.86 MHz), lateral PSF widens ~60 %, near-in sidelobe skirt rises
−22 → −10 dB and becomes the dominant volume clutter (an anechoic cyst went from
−2 dB to −24 dB just by adding the IRs). Symptom: point targets 50–100 % wider than
λz/D while every arrival time is geometrically exact → look at the received
spectrum, not the beamformer.

**Checkpoint hazard:** the `RFDataset` fingerprint covers excitation + geometry but
NOT the impulse responses — after changing the pulse model, delete the RF folder
yourself; resume cannot detect it.

### 2. Sequence design (PW / DW virtual sources)

- **Coverage rule.** A DW from virtual source `(r, −z_s)` only insonifies the cone
  through the aperture edges: at depth `z` it reaches laterally to `a + (a−r)·z/z_s`
  (half-aperture `a`). Every corner of the imaging volume must lie inside *every*
  event's cone; violation fails silently as depth-dependent brightness banding.
- **Tilt saturates.** Compounding sharpens the synthesized TX focus only until the
  tilt span matches the aperture's own half-angle; beyond that, extra sources only
  grind the sidelobe pedestal (~1/N).
- **Derive sources per probe + volume from these rules; never copy a VS layout
  between probes.** Probes are comparable when each runs at its own coverage limit.

### 3. Phantom design

- **Speckle density:** ≥ ~5–10 random scatterers per resolution cell
  `(λz/D)² · (pulse length)/2` — fewer and the texture and every contrast number are
  artefacts of the random draw. Cell volume scales ~λ³ (10 MHz needs ~50× more
  scatterers than 3 MHz for the same volume). Use `make_phantom` (random positions,
  `N(0,1)`·map amplitudes) — a regular lattice gives coherent echoes, not speckle.
- **Anechoic targets:** radius ≥ ~3 PSF or they fill in from their own blurred edges.
- **Wires:** coherent within a resolution cell, so brightness scales with PSF
  volume — keep them dim (~+10 dB over speckle), few, far from contrast targets.
- **Preview before burning hours:** render the phantom + geometry
  (`Reception*.show`), then run ONE event and check speckle statistics
  (Rayleigh: envelope mean/std ≈ 1.91) before launching the full sequence.

### 4. Beamforming

- **Pulse-centre lag:** a band-limited pulse peaks ~half its length after the
  geometric arrival (0.49 mm axially for a 2-cycle 5 MHz model). It is subtracted
  from `coords["t0"]` at simulation time, so `t0` is the *beamforming reference* —
  an echo peaks at its geometric round-trip time and every beamformer reads
  `(t_tx + t_rx − t0)·fs` with no correction. `coords["pulse_center_lag_s"]` is
  provenance only; re-applying it shifts the whole image deep.
- **Delay-reference conventions:** earliest-vs-latest element referencing moves the
  TX time origin by `(d_max−d_min)/c` (≈1 mm misplacement); `das_volume` recovers
  the origin from each event's own delay vector, so any convention beamforms
  correctly. A single 0° plane wave is the discriminating test.
- **Double apodization:** ~λ-wide elements already taper the aperture via their own
  directivity; adding a Hann RX taper on top halves the effective aperture
  (measured 0.98 vs 0.52 mm FWHM). Prefer rect RX apodization + low f-number.
- **RCA probes:** long bars receive at the nearest point of the bar, not the element
  centre — `das_rca_volume`, not `das_volume`.

### 5. Honest metrics

- TGC from speckle-only regions (never across an anechoic target), applied
  depth-only; after TGC any clean speckle is a fair background, before TGC compare
  same-depth only.
- Scale ROIs and exclusion margins with the PSF (λz/D at target depth), not in mm.
- Coherence-factor weighting recovers contrast numbers but destroys speckle texture
  and passes coherent clutter — report plain DAS, quote CF as a ceiling.
- Display: after TGC speckle fills ~30 dB; a 40+ dB window makes normal sidelobes
  look like artefacts.

### 6. Flow & Doppler (measured in `examples/advanced/03_flow_doppler/`, with the control that showed it)

- **Measure the echo centre frequency on the BEAMFORMED signal, not the channel
  RF.** DAS low-passes the data (sample interpolation + coherent aperture
  summation), so the beamformed echo centres below the channel echo — 4.27 vs
  4.46 MHz on a 5 MHz probe. `v ∝ 1/f`, so the channel figure biases every
  velocity low by 4.5 %, flat in radius and independent of speed. *Discriminating
  test:* a plug-flow control went 0.955 → 0.998 of truth, and two independent
  measurements agreed to 0.1 % — beamformed spectrum 4.268 MHz, frequency
  demanded by the velocity error 4.261 MHz. The nominal 5 MHz would be −14 %.
- **Scale the centre-frequency integration BAND to the probe.** An absolute band
  carried over from another probe truncates the echo: `(2, 10) MHz` from a 5 MHz
  probe reported 8.2 MHz for a 12.5 MHz echo whose true centroid is 10.5, scaling
  every velocity by 28 %. Free check that caught it: **a vessel-core ratio above
  1.0 is physically impossible** — a resolution-cell average of a core-peaked
  profile cannot exceed the truth at the core.
- **Elevation is a DESIGN parameter.** Flat 4 mm aperture at 22 mm (slice/lumen
  0.56) → core 0.80×, wall 1.47×; elevation lens focused on the vessel
  (slice/lumen 0.18) → 0.93× / 1.27×. Demonstration, not isolation — the redesign
  moved frequency, depth and lens together.
- **Plug-flow control = the tool for separating scale from gradient.** Identical
  phantom/geometry/sequence/processing, one velocity for all blood. Flat ratio
  vs radius ⇒ uniform scale error; a varying ratio (0.80 at the axis → 1.47 at
  the wall) ⇒ resolution-cell averaging.
- **Profile flattening is dominated by ELEVATION, not the in-plane cell.** An
  unfocused elevation aperture averages out-of-plane blood, which is slower;
  measured, that is a 20 % core deficit against ~1.5 % from the in-plane cell.
  Model it as an elevation average **restricted to the blood chord**
  (`|y| < √(R²−r²)`) — outside the lumen there is no flow signal to average in,
  and omitting the restriction inflates the residual 1.6× (0.76 → 1.19 cm/s) and
  biases the fitted width low (0.69 → 0.50 mm).
- **The elevation WIDTH is measured, not predicted — `λ·z/H` was refuted as its
  depth law.** It matches numerically at one depth (1.7 mm at z = 22, H = 4 mm),
  which is how it got claimed as parameter-free. Discriminating test: a vessel
  tilted 60° spans 18–26 mm inside ONE acquisition, so only depth changes. Over
  19–25 mm the measured core ratio is flat (+0.016, scatter ±0.017) while
  `λ·z/H` predicts +0.048 (chord-restricted) or +0.096 (not). Untested
  hypothesis for why: the elevation far field starts near `H²/λ` ≈ 52 mm, so at
  18–26 mm the aperture is still in its near field. Settling it needs two
  well-separated depths or an elevation-focused probe.
- **Add noise before claiming sensitivity.** Noiseless RF gives a long ensemble
  nothing to average down (scatter fell only 2.58 → 2.50 cm/s, 100 % lumen
  detection everywhere). `add_noise` with ONE shared `reference` across the
  sequences compared — noise belongs to the receiver, not the transmit scheme.
- **Truth for a diametral image plane is `(2/3)·v_peak·cosθ`**, not
  `(1/2)·v_peak`: the voxels sample the radius uniformly, they do not average
  the circular cross-section.
- **Refuted as causes of a uniform velocity deficit** (do not re-open without new
  evidence): wall-filter order (0 → 2 moves the mean 6.44 → 6.73 cm/s),
  depth-restricted centroid (moves the wrong way), receive-aperture angle alone
  (17° → 7° recovers 2.4 %), transit-time decorrelation (flat over a 4× change
  in displacement per lag, +0.3 %).
- **Trap:** decimating slow time to test decorrelation also halves the Nyquist
  velocity — use a control slow enough to stay unambiguous, or the estimate folds
  and the test says nothing.
- **Bookkeeping trap:** each sequence advances the scatterers at *its own*
  emission rate (a compounded frame fires N angles back to back). Get it wrong
  and one sequence's velocities are scaled by N, which reads as a physics result.

- **Sparse 2-D apertures (`examples/advanced/05_vector_flow_spiral/`):** the diffuse
  floor of an aperiodic sparse array (~1/N per point) sums over an extended moving
  vessel and leaks real Doppler power and velocity far outside it (flat −11 to
  −13 dB plateau out to 15 mm; present without noise). Coherently summing spread
  transmits lowers it 6–8 dB; coherence/residual/split-aperture gates cannot reject
  it (it is real blood), flow power can. A multi-angle projection reads along the
  image's measured k, not the geometric (a_tx + a_rx)/2 (lateral part overestimated
  up to 40 %; plug centre 69 → 79 % with measured k). Full list with tests:
  `skills/esdiva-simulate/references/reception.md`.
### 7. Symptom → cause quick table

| Symptom | First suspect |
|---|---|
| PSF wide, timing exact | missing impulse responses (§1) |
| Iso-range sidelobe arcs | missing IRs or too-bright wire |
| Depth brightness banding | VS coverage violated (§2) |
| Anechoic target filled (≫PSF-sized) | clutter floor — check received spectrum |
| Point misplaced ~1 mm | delay-reference convention (§4) |
| Whole image deep-shifted | pulse-centre lag not applied (§4) |
| Metrics collapse on new probe only | fixed-mm ROIs on a different PSF (§5) |
| Velocities low by a few %, flat vs radius | centre frequency taken from channel RF, not beamformed (§6) |
| Doppler profile flattened at the vessel axis | out-of-plane averaging by an unfocused elevation aperture — real, not a bug (§6) |

---

## Field II Correspondence

| Field II | eSDIva | Notes |
|----------|---------|-------|
| `xdc_impulse(Th, ir)` | `transducer.impulse_response = ir` | Per-transducer electromechanical IR |
| `xdc_excitation(Th, exc)` | `transducer.excitation = exc` / `Emission(excitation=...)` | TX only |
| `xdc_focus(Th, ...)` | `transducer.compute_delays(focus_mm=...)` | Existing |
| `xdc_apodization(Th, ...)` | `transducer.compute_apodization(...)` | Existing |
| `calc_hp(Th, pts)` | `Emission(tx)(field_points)` | Emitted pressure (1 derivative) |
| `calc_hhp(tx, rx, pts)` | `Reception(tx, rx).pulse_echo_rf(pts, per_scatterer=True)` (any `method`) | Pulse-echo response / PSF (0 derivatives; bare exc⊛ir⊛ir⊛h) |
| `calc_scat_multi(tx, rx, pos, amp)` | `pulse_echo_rf(pos, amp)` | Per-element scattered RF (0 derivatives, = amp-weighted calc_hhp) |
| `calc_scat_all(tx, rx, pos, amp)` | `synthetic_aperture_rf(...)` | Full matrix capture / synthetic aperture |
| `set_field('att', ...)` | `Emission/Reception(alpha0=..., freq_power=...)` | Attenuation |
| `calc_scat(tx, rx, pos, amp)` (beamformed line) | `scan_focusline(focus_mm, pos, amp)` | Conventional focused scan line |
| `xdc_baffle(Th, soft)` | `transducer.baffle = "soft"` | `cosθ` per patch, every method except `ReceptionPaired` |
| `xdc_dynamic_focus(...)` | Future extension | Requires timeline system |

**Improvements over Field II**:
- Causal power-law attenuation with K-K dispersion referenced at `fc` (Field II uses non-causal minimum-phase)
- Explicit per-element excitation support via shape dispatch `(L,)` vs `(L, E)`, in emission and reception
- Closed-form SIR spectrum `H(ω)` (no sampling, no sub-sample clamp) as an alternative SIR source
- Python/NumPy ecosystem

---

## Performance Bottlenecks

### Benchmark Reference (LinearArrayTransducer E=128, M=1280, P=60501, nfft=8192, 12.5 MHz)

| Mode | Time | Primary Bottleneck |
|------|------|--------------------|
| [A] Mono Global | ~29 s | `compute_h_sir` (Numba, all M patches) |
| [B] Mono Per-Element | ~29 s | Same Numba kernel × E (M/E patches each) |
| [C] Pulsed Pure | ~11 s | `compute_h_sir` only — no FFT |
| [D] Global FFT | ~24 s | Numba + scipy FFT interleaved per batch |
| [E] Per-Element | ~17 min | `rfft` × E × n_batches (FFT-bound) |

### Per-Element Mode Breakdown

Total rfft calls: `E × n_batches = 128 × 15 = 1920` at ~0.53 s each.
Total irfft calls: `n_batches = 15` (one per batch, not per element).
Irreducible on CPU: `E × n_batches × t_rfft ≈ 1020 s`.

### Memory Architecture (Per-Element Mode)

```
WRONG (earlier): zeros((cols, nfft), float32) inside E-loop
  → E × n_batches × 140 MB = 268 GB allocation traffic → OS swap

CORRECT (current): h_pad_buf = zeros((batch_P, nfft), float32) ONCE
  → rfft receives already-nfft input → no scipy internal buffer
  → ONE allocation, reused E × n_batches times
```

### Key Performance Rules

- `scipy.fft.rfft/irfft(workers=-1)` for multithreaded FFT (2-3× over numpy.fft)
- All kernel outputs + freq-domain ops stay float32 → complex64 (half memory vs float64)
- Batch size: `batch_P = 400 MB / (nfft × 4 + 2 × N_freq × 8)` bytes
- Freq-domain accumulation: `irfft(sum_e H_e) = sum_e irfft(H_e)` (linearity) — one irfft per batch preserves interference

### Potential Optimizations (not yet implemented)

| Optimization | Target Mode | Expected Gain |
|-------------|-------------|---------------|
| GPU FFT (cupy/torch) | [E] per-element | 10-50× on rfft |
| Coarser grid | all | P ↓ → fewer batches |
| Async Numba + FFT pipeline | [D][E] | Overlap SIR compute and FFT |

---

## Risky Implementations (Validate Physics/Math)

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

**`elevation_focus_mm` is a RADIUS OF CURVATURE, not a focal depth.** The rim is the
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

**Test gap**: `test_pe_sdi.py` checks only peak ratio (<5%) + correlation (>0.90), both
lag-insensitive — they did **not** catch the 2-sample shift. The guard is now
`test_method_agreement.py`: sample-wise RMS < 1 % at identical `t0`, which a
2-sample shift fails.

### 4. Attenuation Dispersion Referenced at f0 (fixed 2026-09-13)

`tan(y*pi/2)` diverges as y→1. The y≠1 phase must carry the `−|f|·f0^(y−1)` reference
term, otherwise `c` is the phase speed at f→0 and the arrival at `fc` diverges as y→1
(the old "cannot test continuity" symptom: −374 ns instead of −34 ns over 5 cm at
y=1.1). The y=1 phase is `+j(2α/π)f·ln(f/f0)d`, the y→1 limit — it was sign-flipped
(negative dispersion on the default `freq_power=1`). Tests pin high-f-first, continuity
across y=1 and zero dispersion phase at f0. The numba twin must match; clear the numba
cache after editing it (inlined into the spectral kernels).

### 5. Global vs Per-Element Excitation Consistency

Global path tiles `(L,) → (L, E)` and calls same element-loop as per-element path. Previous approaches (global SDI dh vs per-element dh → sum) produced different intermediate cumsums that propagated as 6144-magnitude constant offsets through FFT convolution, causing 150× relative differences near zero crossings.

**Current solution**: both paths use identical per-element dh computation. Trade-off: global path does E separate cumsums instead of 1.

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
