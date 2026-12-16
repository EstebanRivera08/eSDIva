---
paths:
  - "src/esdiva/emission/**"
  - "src/esdiva/reception/**"
  - "src/esdiva/beamforming/**"
  - "src/esdiva/fields.py"
  - "src/esdiva/io/**"
  - "examples/**"
---

# Simulation Pipeline — emission, reception, beamforming, RF storage

What each public simulator does and the imaging-study checklist. Loaded when editing
the simulation, beamforming, I/O code or examples.

## SIR method selection

- **SIR method selection** (Emission and Reception): `"spectral"` (closed-form H(ω), `hsir.sir_spectral`) or temporal `"temporal"` (= `"sdi"`), `"fst"`, `"auto"` (sampled h(t), `hsir.sir_temporal`). Both default to `method=None` = measured-fastest per call — Emission: spectral for monochromatic or per-element groups, else temporal; Reception: temporal for a lossless single-drive summed RF, else spectral. Same physics, same results; every feature (global/per-element excitation, attenuation, soft baffle, transfer function) works with every method.

## Emission quickstart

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

## Reception

**Reception** (pulse-echo RF): one public class — `Reception`,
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
+ `N(0,1)·map(r)` amplitudes (see `examples/learn/10_speckle_phantom.py`). `coords["t0"]` is beam-axis referenced.

```python
from esdiva.reception import Reception
sim = Reception(tx, rx, fs=200e6, c=1540)
rf, coords = sim.pulse_echo_rf(scatterer_pos_mm, scatterer_amp)        # (Erx, Nt)
psf, coords = sim.pulse_echo_rf(pts, per_scatterer=True)               # (P, Erx, Nt) PSF
env, coords = sim.scan_focusline([0, 0, 30], pts, amp, FoverD=2.0,
                                 apodization_type="hanning")           # (Nt,) one B-mode line
```

## Beamforming, Field, RF storage

8. **`src/esdiva/beamforming/`** — standard IQ pipeline: `RF2IQ(rf, coords, f_demod)` → `(iq, coords_iq)` (mix on absolute time per event, `coords_iq["f_demod"]` = the mixing frequency, not necessarily the probe fc), then `DAS(data, coords, tx, rx, pixels_mm, events=None)` (numba, RF or IQ; IQ readings rotated by e^(+j2π·fc·τ); transmit time = earliest wavelet of the firing elements from `delays`/`apodization` (MUST `dasmtx` rule), EXCEPT beyond a focus where it is wrong (+0.3 mm on axis 8 mm past a 20 mm focus, measured 2026-12-16) → focused events carry `virtual_source_mm` (virtual-source model, identical to the old `das_volume`); pixels = grid dict or `(...,3)` array; leading frame axis = one image per frame; `coherence_weight=True` = aperture coherence factor; receive F-number from each element's normal (MUST convex rule; flat arrays take the cheap `planar` kernel); one numba kernel per (IQ, planar, hann, cf) — a branch in the inner loop, even untaken, cost 3-5× (measured), and each variant has its own `__qualname__` or the numba disk cache mixes them up; IQ rotation via phase tables, 2e-5 of peak vs exact). Equals `pymust.dasmtx` on linear/convex (tests/unit/test_beamforming/test_must.py, needs `--with pymust`). `must_param` = MUST `param` fields + convex z_shift. RCA through the same `DAS`: element model from patch geometry, no flag — bar (long side ≥ 2× short side) → distance to its nearest point at every depth (Field II RCA line-element model, Rasmussen 2013 eq. 5), lens cap → its phase centre (`element_lens_centers`, `element_lens_delays`, fitted from the cap's field), other small element → centre; measured single-element arrivals: bar 0.3×10 mm y=3 z=15 centre −0.28 mm vs nearest +0.016; flat 5 mm elevation y=2 z=30 centre −0.078 vs nearest −0.011; lensed (R 20) centre +0.117 vs nearest +0.184 (no exact lens model yet); focused RCA sheets use a line virtual source (point VS put depth 0.25 mm off); diced/tied-matrix RCA = bars ×area ratio (corr 0.9999); `das_rca_volume` removed 2026-12-16; element term costs ~12 % on every array, `DAS_focused_scanline` (one line), `envelope_db` (|IQ| or Hilbert along `axis=-1`), Doppler (`svd_clutter_filter`, `echo_center_frequency` with `fc=0` on beamformed IQ since DAS restored the carrier, `kasai_velocity`). `das_volume` was replaced by `DAS` (2026-12-16).
9. **`src/esdiva/fields.py`** — `Field`: move (`transform`, same 4×4 as the probe) and combine any scalar volume (pressure, PSF, envelope) on a common grid. Recipe: `Field.canvas(grid_dict)` → `Field(vol, coords).transform(T)` → `.resample(canvas)` → `+ - * / **` point by point. Sum POWER (`** 2`) for views fired apart, signed pressure only for one coherent wavefront; `tx * rx` = two-way beam. Accepts `x_mm`-style beamformer axes. (Formerly `PressureField`, renamed without alias.)
10. **`src/esdiva/io/`** — `RFDataset`: checkpointed on-disk RF store (one compressed `.npz` per TX event + `contents.json` with a config fingerprint; atomic writes, resume skips completed events, changed config refuses with a diff; `load_all` sums chunk groups when written with `checkpoint_chunks > 1`). `save_rf_hdf5(path, rf, coords, ...)` / `RFDataset.to_hdf5(path)` export one self-describing HDF5 file (channel data + timing, UFF-compatible field names: `sampling_frequency`/`initial_time`/`sound_speed`) for MATLAB/USTB interchange — the `.npz` store stays the internal checkpoint format.

## Imaging-study checklist

Full recipe and measured evidence: `skills/esdiva-simulate/references/reception.md`.


1. Set `tx.impulse_response` AND `rx.impulse_response` (2-cycle burst at fc), bare
   drive — skipping IRs widens the PSF ~60 % and raises sidelobe clutter (aperture
   diffraction tails dominate the spectrum). The RF-checkpoint fingerprint covers patch geometry, IRs,
   lens sag and medium, so a changed probe refuses the resume; folders written
   before that resume with a warning and leave those unchecked.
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
   `calc_scat`, which still carries the lag) or a system delay. Rect RX apodization
   (element directivity already tapers); RCA bars → the same `DAS` (`rca.columns`, `rca.rows`).
6. Metrics: TGC from speckle-only, PSF-scaled ROIs/margins (λz/D units, not mm),
   plain DAS numbers (CF only as ceiling), ~30 dB display window.
7. **Doppler/flow**: measure the echo centre frequency on the *beamformed*
   signal (DAS low-passes it — channel RF reads 4.5 % high and biases every
   velocity); use a plug-flow control to separate a scale error from
   resolution-cell smoothing; expect elevation (`λz/H`, unfocused) to dominate
   profile flattening (linear arrays); with sparse 2-D apertures expect the
   diffuse floor to leak flow outside the vessel and measure each projection's
   k-vector instead of assuming (a_tx + a_rx)/2; add noise before any sensitivity claim. Measurements and
   the refuted hypotheses: `skills/esdiva-simulate/references/reception.md` § Moving scatterers.

**Visualize**: `plot2D_pressure_slices(p, coords=coords, db_scale=True)` (mono 3D or
transient 4D); `plot2D_transient_slices(...)` for transient planes.
