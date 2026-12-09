# CLAUDE.md

Guidance for Claude Code (claude.ai/code) working in this repo. Keep this file in
sync when code logic changes.

> **Deep reference lives in [`ARCHITECTURE.md`](ARCHITECTURE.md)** — full API
> parameter tables, all emission/reception modes, internal workflows (mode trees,
> data flow), Field II correspondence, performance benchmarks, and the full
> "risky implementations" hazard list. This file holds only what's needed every
> session: overview, commands, module map, a quickstart, physics, and key gotchas.

## Project Overview

eSDIva is a Python acoustic field simulator based on the Tupholme–Stepanishen Spatial
Impulse Response (SIR) method. It models arbitrary transducer geometries as collections
of rectangular patches and computes pressure fields via convolution with excitation pulses.

> **Audience-first documentation (package philosophy).** eSDIva is written for
> ultrasound researchers and students, **not for programmers**. Every docstring and
> comment — public *and* private — must be concise, clear, and **self-sufficient**:
> a physicist must understand the acoustics being computed (and why) without opening
> another file. Explain the physics first, inline. **Never cite markdown files**
> (`ARCHITECTURE.md`, `PE_SDI_kernel_analysis.md`, papers, "see module docstring") from
> a docstring or comment — they drift and the reader may not have them; the code must
> explain itself. Full rules: "Documentation & Comment Philosophy" at the top of
> `.claude/rules/coding-guidelines.md`.

Guidelines load automatically from `.claude/rules/`:
- **coding-guidelines** — code style, testing, commits, **doubt-driven development**
  (never assert an untested physical cause; run the doubt cycle on non-trivial
  physics/diagnosis claims) (always loaded)
- **physics-context** — SIR/SDI theory (loaded when touching `hsir/`, `emission/`, `reception/`, `transducers/`)
- **transducers** — geometry conventions, subdivision, z-convention (loaded when touching `transducers/`)
- **attenuation** — power-law attenuation (loaded when touching attenuation code)

When the user says **"documentation"** or **"the docs"**, they mean the `docs/`
folder (Zensical/MkDocs site). Update the relevant `.md` there whenever the
corresponding code changes.

## Development Commands

`uv` for dependencies, `just` as command runner.

```bash
uv sync                # install + sync venv
uv run <script.py>     # run a script
uv add <package>       # add dependency
just test              # run tests with coverage (alias: just t)
just test-examples     # run every examples/learn + applications script headless (opt-in marker)
just regen-golden      # rewrite tests/regression/golden.npz — ONLY after an intentional numerical change, say why in the commit
just pre-commit        # ruff-check, ruff-format, ty, codespell, numpydoc (alias: just pc)
just serve-docs        # build + serve Zensical docs locally (hot-reload)
just docs              # build docs only → site/
```

See `.claude/rules/coding-guidelines.md` for the full command list, code style,
testing philosophy, and commit conventions.

### Documentation System

Framework: **Zensical** (MkDocs-based). Config: `zensical.toml` (root). Pages under
`docs/` (`index.md`, `user-guide/*.md`, `api/*.md`, `examples/*.md`). Add a new page
by creating `docs/<section>/newpage.md` and adding it to `nav` in `zensical.toml`.
Page frontmatter sets the nav icon (`icon: lucide/<name>`). Theme/palette configured
under `[project.theme]`. Example figures live next to their script in `expected/`
(`examples/learn/expected/07_psf_1.png`, `examples/advanced/<study>/expected/`),
named after the script; `scripts/sync_example_figures.py` (run by `just docs`/
`serve-docs` and CI) copies them to the gitignored `docs/examples/expected/`, which
docs pages link to. Running an example never writes `expected/` — only
`ESDIVA_UPDATE_EXPECTED=1` / `just figures`. User-guide-only images: `docs/user-guide/assets/`.

## User-Facing Agent Skills (`skills/`)

`skills/` holds portable Agent Skills for **users** of the package (distinct from
`.claude/skills/`, which are maintainer skills for work inside the repo). Plain
`SKILL.md` + `name`/`description` front matter, so Claude Code, Codex (`.agents/skills/`)
and OpenCode all read them unchanged; the repo root doubles as a Claude Code plugin
(`.claude-plugin/`). Two skills: `esdiva-simulate` (SKILL.md + `references/`
transducers, emission, reception, visualization, physics + four `# %%`-celled
templates) and `esdiva-contribute` (issue + small-PR workflow).
`tests/integration/test_skill_templates.py` executes every template, so a public API
change fails CI instead of a user's first session.
`skills/esdiva-simulate/references/api-map.md` is GENERATED (`just api-map` →
`scripts/gen_api_map.py`): every public signature + `file:line` + a module-ownership
table, read by the `/esdiva` skill and agents before any source. `tests/integration/test_api_map.py`
fails when it is stale — rerun `just api-map` after a public API change. Keep the references in sync when
a public API, convention or default changes — they are documentation users read
without the code. Install matrix: `skills/README.md`. Root `AGENTS.md` points
non-Claude agents at both this file and `skills/`.

## Architecture

### Module Structure (subject to change as project evolves)

1. **`src/esdiva/hsir/`** — Spatial Impulse Response computation. **Core engine — modify carefully.**
2. **`src/esdiva/transducers/`** — Transducer geometry. Under active development; prioritize generalization, keep backward compatibility. Elevation lenses on linear/convex/RCA arrays are any profile `z(y)` (`elevation_profile_mm`, one tiler `geometry_utils.elevation_profile_quads`; `elevation_focus_mm` = circular case; single element = `ElevationProfileTransducer`). `RowColumnAddressedTransducer` = container of two crossed `LinearArrayTransducer`s (`.columns`, `.rows`).
3. **`src/esdiva/emission/`** — Emission simulation (`Emission`, deprecated `eSDIva` alias). **Primary API — keep intuitive/consistent.**
4. **`src/esdiva/reception/`** — Reception simulation (`Reception`, backed by `ReceptionConventional`). **Primary API.**
5. **`src/esdiva/attenuation/`** — Power-law attenuation transfer functions.
6. **`src/esdiva/utilities/`** — Helpers, surface subdivision, brain-atlas integration.
7. **`src/esdiva/plotting/`** — Visualization (2D Matplotlib, 3D PyVista); `scene_style` = the dark scene style for renders and movies (`dark_scene`, `add_db_volume`, `look_at`, `fade_volume`, `ease`).
8. **`src/esdiva/beamforming/`** — RF post-processing: `DAS_focused_scanline` (one line), `das_rca_volume` (numba 3-D DAS for row-column plane-wave sequences), `das_volume` (general numba 3-D DAS, TX=RX: each event dict carries `delays`/`apodization` + `virtual_source_mm` (DW z<0 / focused z>0 / synthetic-aperture z≈0) or `angles_deg` (PW/multiplane (θx,θy)); the TX time origin is recovered from the event's own delays, so no min/max delay-reference convention is assumed; `coherence_weight=True` multiplies each voxel by its aperture coherence factor to suppress incoherent clutter), `envelope_db`. (Diverging waves use `das_volume` with `virtual_source_mm` z<0 — the former `das_dw_volume` was a redundant subset, removed.)
9. **`src/esdiva/fields.py`** — `Field`: move (`transform`, same 4×4 as the probe) and combine any scalar volume (pressure, PSF, envelope) on a common grid. Recipe: `Field.canvas(grid_dict)` → `Field(vol, coords).transform(T)` → `.resample(canvas)` → `+ - * / **` point by point. Sum POWER (`** 2`) for views fired apart, signed pressure only for one coherent wavefront; `tx * rx` = two-way beam. Accepts `x_mm`-style beamformer axes. (Formerly `PressureField`, renamed without alias.)
10. **`src/esdiva/io/`** — `RFDataset`: checkpointed on-disk RF store (one compressed `.npz` per TX event + `contents.json` with a config fingerprint; atomic writes, resume skips completed events, changed config refuses with a diff; `load_all` sums chunk groups when written with `checkpoint_chunks > 1`). `save_rf_hdf5(path, rf, coords, ...)` / `RFDataset.to_hdf5(path)` export one self-describing HDF5 file (channel data + timing, UFF-compatible field names: `sampling_frequency`/`initial_time`/`sound_speed`) for MATLAB/USTB interchange — the `.npz` store stays the internal checkpoint format.

### Key Design Patterns

- **Patch-based discretization**: transducers decompose into small rectangular patches; `no_sub_x`/`no_sub_y` control subdivision density and accuracy.
- **Lazy geometry loading**: `TransducerBase` defers element-center/patch-vertex computation until needed.
- **SIR method selection** (Emission and Reception): `"spectral"` (closed-form H(ω), `hsir.sir_spectral`; Reception default; Emission default `None` = fastest per mode, see gotcha 7) or the temporal SIR `"temporal"` (= `"sdi"`), `"fst"`, `"auto"` (sampled h(t), `hsir.sir_temporal`, then FFT). Same physics, same results; every feature (global/per-element excitation, attenuation, soft baffle, transfer function) works with both.
- **Unit convention**: user-facing APIs use mm (`_mm` suffix); internals use SI (m, s).
- **Monochromatic vs transient**: monochromatic returns the amplitude `|P(r, fc)|`, `p.shape = (Nx, Ny, Nz)`; transient returns SIGNED pressure (compression > 0, rarefaction < 0 — needed for PNP/MI and superposition; pyMUST `mkmovie`/`simus` are signed too; take `abs`/envelope for maps), shape `(Nt, Nx, Ny, Nz)` with `coords["t0"]`/`coords["dt"]`.

### Coordinate System
- X: lateral (across array elements) · Y: elevation (perpendicular to imaging plane) · Z: axial (beam propagation, depth)

### Medium Properties (override in constructor)
- `c=1540` m/s · `rho=1.0` kg/m³ · `fs=200e6` Hz · `alpha0=None` (attenuation disabled by default)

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

### Brain Atlas Integration
Uses BrainGlobe API to map acoustic fields onto anatomical structures. Requires
downloading atlas data (rat, mouse, ...) on first use.

## Simulation Quickstart

Full parameter tables, all modes, return conventions, and visualization options:
see [`ARCHITECTURE.md` § Full API Reference](ARCHITECTURE.md#full-api-reference).

```python
from esdiva.transducers import LinearArrayTransducer
from esdiva.emission import Emission

# 1. Transducer (mm units; no_sub_x/no_sub_y are required, keyword-only)
tx = LinearArrayTransducer(
    n_elements=64, element_width_mm=0.25, element_height_mm=12.0,
    kerf_mm=0.05, no_sub_x=2, no_sub_y=4, frequency_Hz=5e6,
)

# 2. Beamforming (multi-element only)
tx.compute_delays(focus_mm=[0, 0, 30])
tx.compute_apodization(focus_mm=[0, 0, 30], FoverD=2.0)

# 3. Field grid (mm)
field_points = {"x_extent": [-5, 5], "y_extent": [-0.5, 0.5],
                "z_extent": [5, 55], "dx": 0.1, "dy": 1.0, "dz": 0.2}

# 4. Emission — 4 modes via constructor flags:
sim = Emission(tx, monochromatic=True)            # |P(r, fc)| at fc → (Nx,Ny,Nz)
sim = Emission(tx)                                 # pulsed transient (raw SIR) → (Nt,...)
sim = Emission(tx, fs=200e6, excitation=exc)       # global excitation (L,)
sim = Emission(tx, fs=200e6, excitation=exc_LE)    # per-element excitation (L,E)
p, coords = sim(field_points)                      # method: ctor or per call; (pressure, coords)
```

**Reception** (pulse-echo RF): one public class — `Reception` (the fast PE-SDI kernel),
with `ReceptionConventional` (conventional Tupholme-Stepanishen) as the sampled-convolution
backend it delegates to. Both share `ReceptionBase` (`base.py`). Physics: the pulse-echo
signal carries the 3rd derivative of the excitation (`v_pe = ρ₀/2c₀² · E_m ⊛ ∂³v/∂t³`); in
practice that ∂³ is **baked into** the band-limited excitation + TX/RX impulse responses
(`E_m ⊛ ∂³v/∂t³ ∝ e ⊛ h_e ⊛ h_r`), so neither applies an explicit ∂³.
`Reception` selects how `v_pe ⊛ (h_tx ⊛ h_rx)` is evaluated via `method=` (default
`None` = measured-fastest per call, like Emission: **`temporal`** for a lossless single-
drive summed RF, **`spectral`** when a frequency transfer function is unavoidable —
attenuation, per-element drive, or the `per_scatterer` PSF): **`spectral`** (`fs·H_TX·H_RX` from the closed-form SIR spectrum
`hsir.compute_h_sir_spectrum` — per patch `A/(2πl)·D(θ)·sinc(ωΔt1/2)·sinc(ωΔt2/2)·e^{-jωt_c}`,
`rfft(h[n]) ≈ fs·H`; **no forward FFT, no I⁴, no dt clamp**, cost ∝ M, exact, band-limited
bins only);
**`temporal`** (= `sdi`) / **`fst`** / **`auto`** (sample both SIRs; a lossless single-drive
run places each echo in time with no transform, otherwise FFT-convolve — delegates to
`ReceptionConventional`; the string is its SIR-sampling kernel). Every method
supports global `(L,)` and per-element `(L, E)` excitation (spectral: `H_TX = Σ_t D_t·H_TX,t`,
one drive spectrum per TX element inside the fused kernel), the soft baffle, and
attenuation along the round trip TX centre → scatterer → RX element centre. Spectral is
the fastest with attenuation or per-element drives (64-el, 20k scatterers:
52× per-element, 105× attenuated vs the conventional FFT path) — so `method=None` routes
there for those. For lossless single-drive
runs the temporal path places each scatterer's short echo in time (`place_twoway_rf`: RX
SIR sampled per scatterer over its support, pulse convolved once per channel, float64
sums) and is faster than spectral (2026-11-13, i7-13700H: LinearArrayExample 128 el 100k scatterers
3.9 s vs 89 s; 64 el deep focus 0.88 s vs 1.77 s).
**Temporal and spectral are implementation-parallel ONLY on the frequency-domain path**
(attenuation, per-element drive, or `per_scatterer` PSF): there both build the SIR spectrum
and multiply, differing only in how `H` is obtained (closed form vs sampled h then FFT). The
lossless single-drive temporal path deliberately diverges — it skips the transform and places
each echo directly in time — which is why it wins there. Conversely, whenever a frequency
transfer function is non-negotiable (attenuation `H_att(f)`, directivity `D(θ,f)`, dispersion,
bandwidth, per-element drive spectra) the maths must enter Fourier space anyway, and spectral
is then the natural, fastest choice: it already has the closed-form `H(ω)` (no forward FFT),
applies each `H(f)` as one complex multiply per bin, and inverts once — the time-domain
placement cannot carry an `H(f)` without transforming, forfeiting its advantage.
**`ReceptionPaired`** (separate pedagogic class; `method="paired"` raises) — the two-way
delta train `Δδ_pe = D²h_tx ⊛ D²h_rx`, 16 deltas/pair, splats `w = I⁴ v_pe` per corner
event: exact but cost ∝ M²·len(w), warns on construction. Field II shares the convention
(`calc_scat`≡`calc_hhp`, no explicit ∂³), so both coincide with it — adoption
parallel, not justification. Four methods (axis `[emission, reception,
Nt]`): `pulse_echo_rf` (core, =`__call__`; `per_scatterer=True` gives the PSF),
`sequence_rf` (PW/DW event sweep; also takes MOVING scatterers — positions
`(N_events, N_scat, 3)` and/or amplitudes `(N_events, N_scat)`, one cloud per
emission, the flow/Doppler path, `ndim` disambiguating so static calls are
unchanged; the user supplies the trajectory since there is no slow-time clock,
`pos0[None] + v_mm_s[None]*(np.arange(n_ev)/prf)[:,None,None]`; scatterers are
frozen *within* an emission, so the RF carries the inter-emission phase a Doppler
estimator reads, not an intra-pulse shift; `out_path=` checkpoints each event to an
`RFDataset` folder — crash-safe, resumable, refuses a changed config;
`checkpoint_chunks=N` splits each event into N scatterer chunks checkpointed
separately — zero-amplitude grid-sentinel points pin one time grid per event so
the chunk RFs sum exactly),
`synthetic_aperture_rf` (FMC/`calc_scat_all`,
per-element DW basis, decimated), `scan_focusline` (one focused B-mode line, RX
summed in-kernel). `pulse_echo_rf` and `synthetic_aperture_rf` accept the same
`out_path=`/`checkpoint_chunks=` (both route through `sequence_rf`:
`pulse_echo_rf` wraps its current TX focus into a one-event sequence so the
fingerprint covers it; `synthetic_aperture_rf` turns its groups into events —
its `out_path` is an `RFDataset` folder now, no longer a raw `.npy` memmap). `show(scatterer_positions_mm, amplitudes)` previews the setup
in 3-D (TX/RX meshes + scatterers coloured/faded by amplitude). Takes separate TX/RX transducers + scatterer positions; returns
per-element RF `(Erx, Nt)`. Scatterer positions may also be an Emission-style grid
dict (`x_extent`/`dx`…) → regular lattice of unit point targets (PSF maps; NOT a
phantom — periodic lattices give coherent echoes, not speckle). For phantoms use
`esdiva.utilities.make_phantom(extents_mm, n, echogenicity_map)` → random positions
+ `N(0,1)·map(r)` amplitudes (see `examples/learn/10_speckle_phantom.py`). `coords["t0"]` is beam-axis referenced. Full details in
`ARCHITECTURE.md`.

```python
from esdiva.reception import Reception
sim = Reception(tx, rx, fs=200e6, c=1540)
rf, coords = sim.pulse_echo_rf(scatterer_pos_mm, scatterer_amp)        # (Erx, Nt)
psf, coords = sim.pulse_echo_rf(pts, per_scatterer=True)               # (P, Erx, Nt) PSF
env, coords = sim.scan_focusline([0, 0, 30], pts, amp, FoverD=2.0,
                                 apodization_type="hanning")           # (Nt,) one B-mode line
```

**Imaging-study checklist** (full recipe + measured evidence:
[`ARCHITECTURE.md` § Imaging Simulation Recipe](ARCHITECTURE.md#imaging-simulation-recipe-phantom--sequence-studies)):

1. Set `tx.impulse_response` AND `rx.impulse_response` (2-cycle burst at fc), bare
   drive — skipping IRs widens the PSF ~60 % and raises sidelobe clutter (aperture
   diffraction tails dominate the spectrum). RF-checkpoint fingerprint does NOT
   cover IRs: delete the RF folder after changing the pulse model.
2. Derive PW/DW virtual sources per probe from the coverage rule (every volume
   corner inside every event's cone) — never copy a VS layout between probes.
3. Phantom: ≥5–10 scatterers per resolution cell (cell ~λ³), anechoic targets
   ≥3 PSF radii, wires dim (+10 dB) and far from contrast targets.
4. Preview (`sim.show`) + one-event speckle check BEFORE the long run.
5. Beamform: `coords["t0"]` is the **beamforming reference**, not the instant of
   the first sample — it is set so an echo peaks at its geometric round-trip time
   (the two-way pulse lag is already subtracted), matching what USTB calls
   `initial_time` and what MUST's `dasmtx` assumes. So **any** beamformer, built-in
   or custom, reads the sample at `(t_tx + t_rx − t0)·fs` with no lag term;
   `t_offset_s` defaults to `0.0` and exists for foreign RF (raw Field II
   `calc_scat`, which still carries the lag) or a system delay. `das_volume`
   additionally recovers each event's delay reference. Rect RX apodization
   (element directivity already tapers); RCA bars → `das_rca_volume`.
6. Metrics: TGC from speckle-only, PSF-scaled ROIs/margins (λz/D units, not mm),
   plain DAS numbers (CF only as ceiling), ~30 dB display window.
7. **Doppler/flow**: measure the echo centre frequency on the *beamformed*
   signal (DAS low-passes it — channel RF reads 4.5 % high and biases every
   velocity); use a plug-flow control to separate a scale error from
   resolution-cell smoothing; expect elevation (`λz/H`, unfocused) to dominate
   profile flattening (linear arrays); with sparse 2-D apertures expect the
   diffuse floor to leak flow outside the vessel and measure each projection's
   k-vector instead of assuming (a_tx + a_rx)/2; add noise before any sensitivity claim. Measurements and
   the refuted hypotheses: `ARCHITECTURE.md` § Imaging Recipe 6.

**Visualize**: `plot2D_pressure_slices(p, coords=coords, db_scale=True)` (mono 3D or
transient 4D); `plot2D_transient_slices(...)` for transient planes.

---

## Mathematical Foundations

All SIR/SDI equations — trapezoidal SIR params, the SDI delta train, the sum
over M patches, the emission/pulse-echo signal chains, the three PE-SDI
evaluations (`spectral`/`paired`/conventional), causal power-law attenuation, and
plane-wave steering delays — live in `.claude/rules/physics-context.md`, which
auto-loads whenever you touch `hsir/`, `emission/`, `reception/`, or
`transducers/`. Attenuation *implementation* rules: `.claude/rules/attenuation.md`.
Kept in one place so the physics can't drift between two copies.

---

## Key Gotchas (read before editing core)

Quick checklist — full rationale, locations, and history in
[`ARCHITECTURE.md` § Risky Implementations](ARCHITECTURE.md#risky-implementations).

1. **SDI float32 cumsum cancellation** — the inline double cumsum in `compute_parallelized_sir_optimized` (`sir_temporal.py`) accumulates in a float64 scalar (`acc`/`acc2`) and writes back to the float32 `d2h`/`h_out`. The delta placement in `_place_sir_sdi_deltas` casts each split write with `np.float32(...)` before the `+=` (matches the cumsum's rounding). Residual ~0.004% of peak. SIR test tolerance: `rtol=0.005, atol=0.005×peak`.
2. **d2h_all ≠ d2h_per_element.sum()** — float32 non-associativity (~5e-8). Never compare with `atol=0`.
3. **PE SDI on-axis lag must be 0** — the delta placement in `sir_paired.py` was once a 2-sample lag bug; `tests/unit/test_psimulation/test_method_agreement.py` is the guard (sample-wise RMS < 1 % at identical `t0`, which a 2-sample shift fails).
4. **Attenuation dispersion is referenced at f0 = fc** (fixed 2026-09-13) — the y≠1 phase needs the `−|f|·f0^(y−1)` term (else `c` is the phase speed at f→0 and the fc arrival diverges as y→1) and the y=1 phase is `+j(2α/π)f·ln(f/f0)d` (was sign-flipped: negative dispersion on the default `freq_power=1`). Tests pin high-f-first, y→1 continuity, zero phase at f0.
5. **Global vs per-element excitation** — both paths must use identical per-element dh; divergent cumsums caused 150× near-zero errors.
6. **Numba cache staleness** — after editing kernels, clear `.nb?` cache or fixes "have no effect". Inlined helpers from other modules (`_causal_atten_factor`, `helpers.py`) do NOT invalidate the caller's cache, so clear the whole package:
   ```powershell
   Get-ChildItem -Path src\esdiva -Recurse -Include *.nbi,*.nbc | Remove-Item -Force
   ```
7. **Emission `method=None` picks by measurement, not by feature** — spectral for monochromatic and for per-element drives/attenuation (one FFT for all elements vs one per element: 2.3×, 23× monochromatic), temporal for every single-group transient (1.3–2.5× faster, also with attenuation, TF or soft baffle: each is one multiply per bin either way). Explicit `method=` always wins. Re-measure before changing the rule (`bench` of 64-el array, 12.5k points, 2026-09-13).
8. **Elevation-lens sag is SIGNED and reception SUBTRACTS it** — `_finalize` does `t0 -= (tx+rx).elevation_lens_sag/c`. Positive sag = concave (centre recessed, paths longer); negative = convex. Flipping the sign blurs *nothing* — it moves the whole image `2·sag` in depth (0.34 mm on a 4 mm aperture at R=12 mm) with a sharp PSF and healthy metrics, so it reads as a calibration error. It shipped wrong until 2026-09-11 and 207 tests passed with it. Guarded by `tests/unit/test_psimulation/test_lens_time_origin.py`. Also: `elevation_focus_mm` is a RADIUS — the focus is one sagitta shallower, at `elevation_focus_depth_mm`. Emission needs no such term and has none.
9. **Emission is in pascals because `H` is continuous** (fixed 2026-09-13) — `Emission._sir_spectrum` returns the continuous `H(ω)` (spectral closed form, temporal `dt·rfft(h)`), so `irfft(H·jω·DFT(v))` is Pa, independent of `fs`; monochromatic is `ρ·ωc·|H(ωc)|`. The old `rfft(h)·jω·DFT(v)` was `fs` × Pa. Guarded by the Rayleigh far-field test (amplitude + sign). Reception was always correct (`scale = ρ/2c²·dt`). Verified findings, speed tables and fixed bugs: `skills/esdiva-simulate/references/validation.md`.

## graphify

Knowledge graph at `graphify-out/` (god nodes, communities, cross-file relationships).

- Codebase questions: run `graphify query "<question>"` first when `graphify-out/graph.json` exists. Use `graphify path "<A>" "<B>"` for relationships, `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, smaller than `GRAPH_REPORT.md` or raw grep.
- If `graphify-out/wiki/index.md` exists, use it for broad navigation.
- Read `graphify-out/GRAPH_REPORT.md` only for broad architecture review.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
