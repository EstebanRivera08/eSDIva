# Reception — pulse-echo RF, and how to beamform it

`Reception` simulates the signal a receive aperture records when a transmit aperture
insonifies point scatterers. The pulse-echo signal is the two-way SIR convolved with
the drive,

    v_pe = ρ₀/2c₀² · E_m ⊛ ∂³v/∂t³ ,   with   h_two-way = h_tx ⊛ h_rx

and that third derivative is **already baked into** the band-limited excitation and
the TX/RX impulse responses (`E_m ⊛ ∂³v/∂t³ ∝ e ⊛ h_e ⊛ h_r`). Neither eSDIva nor
Field II applies an explicit ∂³ — which is why the output matches Field II
`calc_scat` directly.

```python
from esdiva.reception import Reception
sim = Reception(tx, rx, c=1540.0, rho=1.0, fs=100e6,
                excitation=e, method="spectral", alpha0=None, verbose=True)
```

`tx` and `rx` are separate transducers. If they are physically the same probe pass
`rx = tx.copy()` — sharing one object lets the transmit delays/apodization corrupt
the receive channels, and `sequence_rf` refuses it.

## What this RF is a model of — and what it cannot contain

The scattering model is Jensen's (JASA 89(1), 1991), the one Field II implements:
**weak (first-order Born) scattering from independent point targets in a homogeneous
medium**. Each scatterer contributes `amplitude × (h_tx ⊛ h_rx)` and nothing else.
Everything below is therefore absent from the RF by construction — it will never
appear, no matter how the phantom is built:

- **Multiple scattering, reverberation, body-wall clutter, comet tails** — a scatterer
  never sees another scatterer's field.
- **Shadowing and enhancement.** A dense or strongly reflecting region does not weaken
  the echoes behind it; the acoustic shadow under a stone or a rib is not there.
- **Specular reflectors.** Amplitudes are frequency-independent, angle-independent
  scalars, so there is no impedance-controlled reflection coefficient and no
  mirror-like surface. A bone surface, a needle, a vessel wall or a catheter modelled
  as a sheet of points gives a bright layer, not real specular behaviour (no
  angle-dependent dropout, no reverberation between two interfaces).
- **Frequency-dependent scattering** *(not yet)*. No Rayleigh `f⁴` law, no scatterer-size
  effects — approximate it by simulating scatterer classes separately and filtering each;
  the spectrum of an echo is the pulse spectrum shaped only by diffraction and
  attenuation.
- **Refraction and true 3-D aberration.** One global `c` sets both the simulation and
  the geometry, so there is no skull, no fat layer, no sound-speed map. Two related
  studies *are* supported and worth offering instead: a global speed **mismatch**
  (beamform with `c' ≠ c_sim` — a uniform error, not aberration), and a **near-field
  phase screen** (per-element delay/amplitude errors written into an event's `delays`
  and `apodization`, and channel shifts applied to the returned RX data). A phase
  screen at the aperture is the standard first-order aberration model; what is missing
  is refraction distributed along the propagation path.
- **Motion is resolved between emissions, not within one.** `sequence_rf` accepts a
  moving cloud — `(N_events, N_scat, 3)`, one cloud per emission — so flow, Doppler
  and speckle decorrelation are first-class (see "Moving scatterers" below). What it
  cannot show is an intra-pulse Doppler frequency shift: the scatterers are frozen
  while each echo is formed, and the RF carries only the phase shift *between*
  emissions. That is what every Doppler estimator reads, and it is the same modelling
  boundary Field II works within. The medium is still linear and non-viscous, so this
  buys Doppler and decorrelation, not elastography or shear waves.
- **Nonlinearity.** No harmonic imaging, no pulse-inversion contrast, no microbubbles.
- **Electronics — absent by design, not pending.** No thermal or electronic noise, no
  TGC, no ADC quantisation, no element crosstalk, and one impulse response per
  transducer (per-element responses and a separate receive-electronics transfer
  function are *not yet* supported). The
  RF is a noiseless, unamplified, infinite-dynamic-range signal — add noise yourself if
  the study needs a realistic SNR or a CNR that means something.
- **Absolute echo calibration.** Amplitudes are relative; there is no backscatter
  coefficient in physical units.

Two consequences worth stating to a user out loud, because they change how a result
should be read: a simulated B-mode has **no clutter floor** other than the beam's own
sidelobes and the speckle you created, so contrast numbers are optimistic against a
real scanner; and an anechoic lesion is *perfectly* anechoic, so its measured CNR is
bounded by your scatterer statistics, not by physics.

Attenuation, when enabled, is one global power law over the whole path — a per-region
map is *not yet* available. Full table of exclusions with the reason for each:
`references/physics.md` § "What eSDIva cannot compute".

## The calls

| Call | Returns | Use for |
|---|---|---|
| `pulse_echo_rf(pos_mm, amp)` (= `__call__`) | `(Erx, Nt)` | one transmit, per-channel RF |
| `pulse_echo_rf(pos_mm, per_scatterer=True)` | `(N_scat, Erx, Nt)` | the PSF of each point |
| `sequence_rf(pos_mm, amp, tx_events)` | `(N_events, Erx, Nt)` | PW / DW / multi-event acquisitions |
| `synthetic_aperture_rf(...)` | per-element DW basis | FMC, Field II `calc_scat_all` |
| `scan_focusline(focus_mm, pos_mm, amp, FoverD=...)` | `(Nt,)` | one focused RF line (`envelope_db` for B-mode) |

`scan_focusline` recomputes TX **and** RX focus from `focus_mm` and beamforms on
receive inside the SIR kernel — that is Field II `calc_scat`'s own receive
beamforming: about `E_rx`× cheaper than per-channel RF plus an external sum, and
with no sample-interpolation loss. Loop it over lines to build a conventional B-mode.

`downsampling=N` decimates the time axis with anti-aliasing after simulation. Always
prefer it to lowering `fs`: the SIR needs the fine grid, the output does not.

## `method=` — how the two-way convolution is evaluated

All backends compute the same physics; they differ in cost.

- `None` (default) — auto: pick the measured-faster backend per call. `"temporal"` for a
  lossless, single-drive, summed RF (tight echoes placed in time); `"spectral"` whenever a
  frequency transfer function is unavoidable — attenuation, a per-element drive, or the
  per-scatterer PSF. Pass an explicit `method` to force one.
- `"spectral"` — `fs·H_TX·H_RX` from the closed-form SIR spectrum (per patch:
  area × two sincs × a delay phasor), no forward FFT, cost ∝ M (patches), exact,
  band-limited bins only. Fastest for deep/steered geometries, per-element and
  attenuated runs (64 elements, 20k scatterers: 52× per-element, 105×
  attenuated); the temporal solver below beats it for tight shallow echoes.
- `"temporal"` (= `"auto"`) / `"fst"` / `"sdi"` — the time-domain scattering solver
  (`ReceptionConventional`): build both one-way SIRs with that sampling kernel, then place
  each scatterer's short echo at its own sample offset — no FFT over the depth window.
  `"auto"` fills each SIR with `sdi` (corner deltas) where the patch trapezoid is wide and
  `fst` (fills the trapezoid) where narrow — best of both, so `"temporal"` maps to it;
  pass `"fst"`/`"sdi"` to force one kernel. Fastest when echoes are tight (shallow, near
  focus, high fc); attenuated or per-scatterer runs fall back to FFT convolution. Same RF
  (corr ~1.0). See `reception-backends.md` for the full comparison.

Every method supports a global `(L,)` or per-element `(L, E)` excitation (spectral forms
`H_TX = Σ_t DFT(e_t)·H_TX,t`), `tx.baffle`/`rx.baffle = "soft"`, and attenuation along
the round trip TX centre → scatterer → RX element centre.
- `ReceptionPaired(tx, rx, ...)` (separate class; `method="paired"` raises) — the pedagogic two-way delta train. Exact, no FFT, but cost ∝ M², so
  far slower; it warns on construction. For teaching or auditing the kernel only.

## Scatterers

Three ways to supply targets:

1. **Explicit points** — `(N, 3)` mm positions plus `(N,)` amplitudes. Wires,
   isolated targets, resolution studies.
2. **A grid dict** — the same `x_extent`/`dx`… form as emission, giving a regular
   lattice of unit points. That is a **PSF map, not a phantom**: a periodic lattice
   returns coherent lattice echoes, not speckle.
3. **A phantom** — for tissue:

```python
from esdiva.utilities import make_phantom
pos_mm, amp = make_phantom(extents_mm, n_scatterers=200_000,
                           echogenicity_map=g, seed=0)
```

Positions are uniform random in the box and amplitudes are `N(0,1)·map(r)`, so an
anechoic region (`map = 0`) is silent and a region of gain `g` has echo energy ∝ `g²`.
Fully developed speckle needs **5–10 scatterers per resolution cell** (cell ≈ λ·F#
laterally × half a pulse length axially); fewer gives a grainy, non-Rayleigh texture
that is not tissue.

`sim.show(pos_mm, amp)` previews the setup in 3-D (both meshes, scatterers faded by
amplitude). Run it before every long acquisition.

## Sequences and checkpointing

An event is a dict carrying `"delays"` and `"apodization"` `(E,)` arrays — the
transmit focal law. Build them from the wavefront you want:

```python
centers = probe.element_centers                  # (E, 3) in METRES
d = np.linalg.norm(centers - vs_mm * 1e-3, axis=1) / c
event = {"delays": (d - d.min()).astype(np.float32),
         "apodization": np.ones(len(centers), np.float32)}
# For a FOCUSED transmit also add "virtual_source_mm": focus_mm (read by DAS only).
rf, coords = sim.sequence_rf(pos_mm, amp, events, out_path="rf_store")
```

A Hadamard-coded sequence is plain events with signed apodization: emission k fires
the caps with `hadamard(n)[k]` (±1), and the n single-source RFs are recovered from
one frame of coded RFs as `H.T @ coded / n`.

With `out_path` each event is written the moment it finishes, so a crash costs at
most the event in flight and re-running resumes. The store fingerprints probe,
medium, excitation, scatterers and events — a changed configuration raises with a
diff instead of silently mixing incompatible data. `checkpoint_chunks=N` splits one
event into N scatterer chunks (RF is linear in the scatterers); zero-amplitude
sentinel points pin one common time grid so chunks sum sample-exactly. Size chunks
at roughly 10–15 min each.

`pulse_echo_rf` and `synthetic_aperture_rf` accept the same two arguments and route
through `sequence_rf`.

**Recommend `sequence_rf` for any phantom study, static or moving.** The same result
is reachable by hand — loop `pulse_echo_rf` per transmit (and per cloud, if the
medium moves) and stack — and the physics is identical, so offer that when a user
wants to see the steps. But steer real runs to `sequence_rf`: it is the only path
with on-disk checkpointing (a killed 6-hour job resumes instead of returning
nothing), the config fingerprint that refuses to mix incompatible data,
`checkpoint_chunks=` for bounding loss inside one event, and `t0_per_event`
collected for the beamformer. Reserve `pulse_echo_rf` for a single acquisition or a
PSF map.

```python
from esdiva.io import RFDataset
ds = RFDataset("rf_store"); ds.summary()
rf, coords = ds.load_all()
ds.to_hdf5("channels.h5")      # UFF-compatible fields for MATLAB / USTB
```

`coords["dt"]` is shared; `coords["t0_per_event"]` gives each event its own
beam-axis time origin (the grid depends on that event's delays, and on where its
scatterers are). Beamform each event with **its own** `t0`.

## Moving scatterers (flow, Doppler, decorrelation)

Give `sequence_rf` a `(N_events, N_scat, 3)` stack instead of `(N_scat, 3)` and every
emission sees its own cloud. eSDIva has no slow-time clock, so the trajectory is the
user's to write — for constant flow that is one line:

```python
t = np.arange(n_events) / prf                        # slow-time, s
pos = pos0[None] + v_mm_s[None] * t[:, None, None]   # (N_events, N_scat, 3)
rf, coords = sim.sequence_rf(pos, amp, events, out_path="rf_store")
```

Any pulsatile, cardiac or decorrelating trajectory is the same call. `amplitudes` may
also be per event, `(N_events, N_scat)`: the scatterer count is fixed for the
sequence, so a zero amplitude is how a scatterer that has left the region of interest
— or a destroyed contrast bubble — is retired. Checkpointing works unchanged, and the
fingerprint covers the positions by value, so two different flows cannot be mixed in
one store. `synthetic_aperture_rf` takes the same stack (one cloud per transmit
group) to model motion during a slow FMC acquisition.

Two things to get right, and to tell the user about:

- **Aliasing.** The unambiguous axial velocity is `v_nyquist = c·PRF/(4·fc)`. Beyond
  it the inter-emission phase wraps and the estimate folds.
- **Beam-to-flow angle.** Only the axial component is visible: flow perpendicular to
  the beam produces no Doppler shift at all. A vessel must be tilted.

The scatterers are frozen during each emission, so this models the phase shift
*between* emissions — what every Doppler estimator reads — not an intra-pulse
frequency shift. eSDIva ships no Doppler estimator or clutter filter; `examples/advanced/03_flow_doppler/`
shows both written in a few lines of numpy.

### Doppler: what was measured, and what was ruled out

These come from `examples/advanced/03_flow_doppler/`, each with the control that established it. Quote
them as measurements, not as intuition — and do not re-derive the refuted ones.

**Established.**

- **Measure the centre frequency on the BEAMFORMED signal, not the channel RF.**
  Delay-and-sum low-passes the data (interpolation between RF samples plus
  coherent summation across the aperture), so the beamformed echo centres
  *below* the channel echo: 4.27 against 4.46 MHz on a 5 MHz probe. Since
  `v ∝ 1/f`, feeding the channel figure to the estimator biases every velocity
  low by 4.5 %, uniformly, at every radius and every speed. *Test:* a plug-flow
  control went 0.955 → 0.998 of its known velocity, and the beamformed spectrum
  (4.268 MHz) independently matched the frequency the velocity error demanded
  (4.261 MHz) to 0.1 %. This is why Loupas's estimator takes its frequency from
  the same IQ it processes.
- **Never use the probe's nominal frequency.** The worked example measures
  2.45 MHz on a 3 MHz probe — a −18 % velocity bias before anything else goes
  wrong. The ratio held at 0.85, 0.84 and 0.82 of nominal across 5, 12.5 and
  3 MHz rebuilds of it, and was still measured every time rather than assumed.
- **Scale the centroid's integration BAND to the probe, never absolute numbers.**
  A band left over from another probe truncates the echo spectrum and rescales
  every velocity. Measured: `(2, 10) MHz` carried over from a 5 MHz probe cut the
  top off a 12.5 MHz echo and reported 8.2 MHz instead of 10.5 — a 28 % velocity
  error, on top of a pipeline that was otherwise correct.
- **A vessel-core ratio above 1.0 is physically impossible — use it as a free
  check.** A resolution-cell average of a profile that is *peaked* at the core
  cannot exceed the truth there; averaging a maximum with its neighbours can only
  pull it down. A core reading of 1.19× is what exposed the band bug above. Any
  velocity calibration can be sanity-checked this way without a control run.
- **A plug-flow control separates a scale error from a gradient error.** Same
  phantom, geometry, sequence and processing, one velocity for all blood. A flat
  ratio across radius = uniform scale error; the Poiseuille case's 0.80 → 1.47
  pattern is the gradient sitting on top of it. This is the single most useful
  control for any velocity-estimation bug.
- **Elevation is the axis that decides whether a velocity is trustworthy, and it
  is a DESIGN parameter, not just a modelling one.** An unfocused aperture
  averages in out-of-plane blood, which is slower. Measured across a redesign:
  a flat 4 mm aperture at 22 mm (elevation slice ~1.7 mm, 0.56 of the lumen) read
  0.80× at the vessel core and 1.47× at the wall; an elevation LENS focused on the
  vessel, slice 0.36 mm against a 2.0 mm lumen (0.18), read 0.93× / 1.27×. The
  redesign moved frequency, depth and lens together, so it demonstrates rather
  than isolates — but the design lesson stands: size the elevation slice against
  the target before blaming the estimator.
- **`λ·z/H` is NOT established as the elevation width's depth law** — it was
  claimed here and then refuted. It matches numerically at one depth, which is
  the trap. *Test:* a vessel tilted 60° spans 18–26 mm within a single
  acquisition, so only depth varies; the measured core ratio over 19–25 mm is
  flat (+0.016, band scatter ±0.017) where `λ·z/H` predicts +0.048 to +0.096.
  Report a fitted elevation width as measured for that geometry. (Untested
  hypothesis for the discrepancy: an unfocused aperture's far field starts near
  `H²/λ` — 52 mm for 4 mm at 5 MHz — so the cone does not apply at these depths.)
- **Model the elevation average over the BLOOD CHORD only** (`|y| < √(R²−r²)`):
  outside the lumen there is no blood and so no flow signal to average in.
  Ignoring that inflates the residual 1.6× (0.76 → 1.19 cm/s) and biases the
  fitted width low (0.69 → 0.50 mm).
- **Noise must be added before any sensitivity claim.** Noiseless RF gives a
  longer ensemble nothing to average down: velocity scatter fell only
  2.58 → 2.50 cm/s and every sequence detected 100 % of the lumen. Add it with
  `esdiva.utilities.add_noise`, one `reference` shared by every sequence being
  compared.
- **For an image plane cutting a vessel along a diameter, the true mean velocity
  is `(2/3)·v_peak·cosθ`**, not the `(1/2)·v_peak` of a circular cross-section
  average — the voxels sample the radius uniformly. Getting this wrong reports a
  bias that is not there.

**Refuted — do not re-open without new evidence.** Each was tried as the cause of
a uniform 4.5 % deficit and failed: wall-filter order (0 → 2 moves the mean only
6.44 → 6.73 cm/s), a depth-restricted centre frequency (moves the *wrong* way),
receive-aperture angle alone (17° → 7° recovers 2.4 %), and transit-time
decorrelation (flat across a 4× change in displacement per lag; worth +0.3 %).

**A trap in the decimation test:** decimating slow time to probe decorrelation
also halves the Nyquist velocity. Run it on a control slow enough to stay
unambiguous, or the estimate folds and the result is meaningless.

### Vector Doppler with a sparse 2-D aperture: what was measured

From `examples/advanced/05_vector_flow_spiral/` (252 diverging caps on a golden spiral,
3.6 λ pitch at 1 MHz, multi-angle Doppler + least-squares vector fit, one phantom).
Only results backed by a discriminating run are listed.

- **A sparse aperture leaks flow far outside the vessel, and noise is not the cause.**
  An aperiodic sparse array turns grating lobes into a diffuse floor of about 1/N of
  the peak power per point. Blood is an extended moving target, so every flowing
  point adds its floor: the leaked echo carries real Doppler power and real velocity.
  *Test:* without receiver noise, 80 % of the shown arrows were off the vessel; imaged
  out into a margin with no scatterer at all, flow power fell within ~1.5 mm of the
  wall (main lobe) and then stayed flat at −11 to −13 dB out to 15 mm (floor). A gate
  at −13 dB passes it.
- **Spreading and coherently summing the transmits lowers that floor** (two-way
  floor): 8 spread caps summed before receive beamforming lowered the plateau by
  6–8 dB and raised the share of arrows on flow from 20–33 % to ~86 %, at the cost of
  fewer projections (more random error).
- **Leaked echo cannot be rejected by consistency tests.** It is real, coherent blood,
  seen alike by every projection and by both halves of the aperture: Kasai coherence
  |R(1)|/R(0), fit residual and split-aperture agreement gated at chance level. Flow
  power was the best gate (~88 % precision at 80 % recall).
- **A projection reads along the image's local spatial frequency k, not along the
  geometric bisector.** The Doppler phase per frame is k·Δr. With wide sub-apertures
  of directive elements, the image's k differs from (2π f/c)(a_tx + a_rx): measured,
  the geometry overestimated the lateral part by up to 40 % on the outer receive
  petals, compressing every projection toward a common value and scaling the vector
  down. *Test:* plug flow read 69 % at the centre with geometric directions (so not
  blur) and 79 % with k measured in each projection's own image (phase step between
  neighbouring voxels, the spatial counterpart of Kasai's R(1)). Measure k; do not
  assume it.
- **Mean-subtraction clutter filtering on a short packet biases slow Kasai phases
  UP, not down** (N = 8: +18 % at 0.2 rad/frame, +12 % at 0.4, negligible above
  0.8). It cannot explain an under-reading.
- **SVD = mean subtraction when tissue is still**: the strongest singular component
  is then the slow-time mean. Test SVD only with tissue motion or long packets.

- **Sparse elements cannot be fired together as one source.** Elements several
  wavelengths apart (3.6 λ here) form a sparse transmitter: their wavefronts come from
  different centres and delays align them along one direction only. *Test:* a point
  at 50 mm imaged at 49.95 mm with one cap, 51.95 mm (split) with a delayed pair, not
  at all within ±10 mm with a delayed four. Fire them coded (Hadamard) and decode.
- **Hadamard decoding assumes the scatterers stand still over the n coded
  emissions.** Blood moving ~λ/2 during them (16 emissions, 1.6 ms, 0.5 m/s) added
  3 points of systematic vector error against the same caps fired uncoded.

- **More receive sub-apertures saturate quickly.** Splitting the outer receive ring
  into 8 sectors lowered the vector's random error 22 → 18 %; 16 overlapping sectors
  gave no further gain (independent projections predict ~12 %), and 8 disjoint
  half-size sectors matched 8 overlapping ones. Count receive angles as correlated
  looks, not independent ones.
- **More frames do lower that error.** Doubling the Doppler packet (8 → 16) lowered
  the random error by 1.4–1.6× (√2 expected for independent speckle), while a second
  8-frame packet alone matched the first. The plateau is per-cell speckle shared by
  all receive angles; new looks in time average it out. The volume rate halves.
- **A longer packet lowers the mean filter's cutoff (≈ PRF/2N), and that leaks slow
  echoes outside the vessel.** 16 frames with one mean dropped precision 81 → 73 %;
  removing the mean of each 8-frame half (same cutoff as 8 frames, R(1) still over
  16) brought it back to 79 % with no loss in random or systematic error. Keep the
  cutoff fixed when lengthening the packet. The systematic error fell 17 → 14 % with
  either filter, so that gain is not the cutoff.
- **Pool frames before Kasai's arg, not velocity maps after.** Same 16 frames, same
  cutoff: Kasai on all 16 gave 14.3 % systematic vector error (plug flow 10.2 %);
  averaging the velocity maps of two 8-frame halves gave 16.5 % (13.7 %), no better
  than the halves. Identical with and without receiver noise and with plug flow, so
  the bias is in the non-linear arg of a short frame-pair sum, not noise or the
  speed gradient in a cell. (Both R(1) and the k measurement were pooled; which one
  carries the gain is untested.)

**Refuted here:** receiver noise as the source of the false arrows; resolution-cell
blur as the main cause of the flattened profile (plug control); the mean filter as
the cause of the low readings; "ghosts land differently for each aperture half".

## What the RF output actually is (writing your own beamformer)

The built-in beamformers are a convenience, not the interface. The simulator's job
ends at a fully specified RF array, and every quantity you need to reconstruct it
yourself is in the return values plus the transducer objects. Most users eventually
write their own beamformer — Fourier-domain migration, Stolt/f-k, model-based or
adjoint reconstruction, REFoCUS, sparse recovery, a learned network. Feed them
directly.

**The array.** `rf[..., e, n]` is the voltage on receive element `e` at sample `n`,
in the simulator's pressure units (linear, unnormalised, no TGC, no filtering, no
noise). Axis order is always `[event, receive element, time]`; `pulse_echo_rf` drops
the event axis, `per_scatterer=True` prepends a scatterer axis instead.

**The time axis.** One sample period `dt = coords["dt"] = 1/fs` for everything; the
origin is per event.

```python
t = coords["t0"] + np.arange(rf.shape[-1]) * coords["dt"]     # seconds
t = coords["t0_per_event"][e] + np.arange(rf.shape[-1]) * coords["dt"]
```

Traces are zero-padded at the **end** to a common length, so only the origin differs
between events. `t0` is the **beamforming reference**: it is set so that an echo
peaks at its geometric round-trip time, with the two-way pulse lag and the transmit
bulk delay already removed. A custom beamformer therefore samples at

```python
n = (t_tx + t_rx - t0) * fs        # no pulse-lag term, ever
```

where `t_tx` is the transmit travel time from the wavefront's time origin to the
voxel and `t_rx = |r_voxel − r_e| / c`. This is what USTB calls `initial_time` and
what MUST's `dasmtx` assumes, so eSDIva RF drops into either without a correction.
Add a term only for a physical system delay you are deliberately modelling.

**The geometry.** `rx.element_centers` is `(E, 3)` in **metres** — the receive
positions, in the same frame as the field, after any `transform()`. Convert to mm
only at the display boundary. `rx.n_elements`, `rx.fc`, `rx.delays`,
`rx.apodization` complete the aperture description.

**The transmit wavefront.** It is defined entirely by the event's `delays` array,
not by a convention. Element `e` fires at `τ_e = delays[e] − max(delays)` (the bulk
delay is what `t0` already removed). Each firing element sends a wavelet; the wave
reaches a voxel with the earliest:

```python
tau = event["delays"] - event["delays"].max()          # firing instants, s
t_tx = np.min(tau + np.linalg.norm(r_voxel - centers, axis=1) / c)
```

This is exact for plane waves, diverging waves and single-element firings. **Beyond a
transmit focus it is wrong** (the wavefront there is the *latest* wavelet: measured
+0.3 mm on the axis 8 mm past a 20 mm focus), so for a focused transmit use the
virtual-source model with the focus `r_vs` (`z_vs > 0`): `t_ref = mean(τ_e + |r_e −
r_vs|/c)`, `t_tx = t_ref ∓ |r − r_vs|/c` above / below the focus. `DAS` does this when
the event carries `virtual_source_mm`.

**A complete minimal DAS on IQ**, as a template for anything more ambitious (the
standard pipeline RF → `RF2IQ` → DAS; `templates/reception_sequence_das.py` runs it):

```python
iq, coords_iq = RF2IQ(rf, coords, fc)               # (E, Nt), every channel
t0, dt = coords["t0"], coords["dt"]
centers = rx.element_centers                        # (E, 3) m
img = np.zeros(len(voxels_m), complex)
n = np.arange(iq.shape[-1])
for e, ce in enumerate(centers):
    t_read = t_tx + np.linalg.norm(voxels_m - ce, axis=1) / c
    idx = (t_read - t0) / dt                        # fractional sample index
    s = np.interp(idx, n, iq[e].real) + 1j * np.interp(idx, n, iq[e].imag)
    img += s * np.exp(2j * np.pi * fc * t_read)     # put the carrier phase back
```

IQ has lost the carrier: shifting it moves the envelope but not the carrier phase, so
each reading is rotated by e^(+j2π·fc·τ) at its read time τ, or the channels add with
scattered phases. Two more things to get right: interpolate (nearest-sample indexing
costs resolution — linear is the floor; IQ interpolates well because it is slow), and
apply the receive aperture *growth* (F-number
mask) yourself if you want depth-independent resolution, since the raw RF contains
every channel at every depth.

**Checks that catch a wrong custom beamformer.** Simulate one point scatterer at a
known position with `per_scatterer=True`, and verify (a) the peak of channel `e`
lands within a sample of `(t_tx + t_rx − t0)·fs`, and (b) the reconstructed point
appears at the position you put it, not offset by half a pulse length — a constant
axial offset of `≈ pulse_length/2` means a lag term was re-applied that `t0` had
already removed.

**Exporting to another tool.** `RFDataset.to_hdf5(path)` (or
`save_rf_hdf5(path, rf, coords, ...)`) writes one self-describing HDF5 file with the
channel data and timing under UFF-compatible names (`sampling_frequency`,
`initial_time`, `sound_speed`) for MATLAB, USTB, or your own pipeline.

## Built-in beamformers

**Standard route (all examples)**: RF channel data → `RF2IQ` (along time) → `DAS` →
beamformed IQ images.

```python
from esdiva.beamforming import DAS, RF2IQ
iq, coords_iq = RF2IQ(rf, coords, tx.fc)     # (N_events, E, Nt) complex; coords_iq["f_demod"] = tx.fc
img, axes = DAS(iq, coords_iq, tx, rx, grid_mm, events,
                c=1540.0, fnum=0.5, rx_apodization="rect")   # events summed coherently
```

- `RF2IQ(rf, coords, f_demod, decimation=1)` → `(iq, coords_iq)` — mix with the absolute
  time `t0 + n·dt` (each event its own `t0_per_event`), zero-phase low-pass, ×2,
  decimate; `coords_iq` adds `f_demod` (the mixing frequency, usually `probe.fc`; DAS
  must undo exactly it) and the decimated `dt`. Keep the IQ rate ≳ 5× the
  echo bandwidth (DAS interpolates linearly: −1.5 % peak at 5×, −8 % at 2.5×).
  `IQ2RF(iq, coords_iq)` → `(rf, coords)` goes back.
- `DAS(data, coords, tx, rx, pixels_mm, events=None)` — general 3-D DAS, same
  arrays as `Reception(tx, rx)` (TX and RX may differ: pitch-catch, sub-apertures);
  `events=None` = one event from `tx.delays`/`tx.apodization`. RF (float32 out) or IQ (complex64 out; carrier phase restored, needs
  `coords["f_demod"]`). Events need only `delays`/`apodization` (earliest-wavelet transmit
  time); **focused transmits add `virtual_source_mm`**. Pixels: grid dict or any
  `(..., 3)` array (mm). Data `(frames, events, E, Nt)` → one image per frame (a
  Doppler packet), with `t0_per_event` sliced per frame when it holds one value per
  shot. The beamformed IQ keeps the carrier along depth (one step dz turns the phase
  by ≈ 2π·f·2dz/c). Receive F-number judged from each element's normal (flat
  arrays reduce to |x − x_e| ≤ z/(2F#)), so convex probes work on a
  polar grid; a flat gate put a 20° point 3 mm off (measured). Inspired by MUST
  (Garcia) and Perrot et al. 2021 ("So you think you can DAS?"); gives the same image
  as `pymust.dasmtx` on linear and convex arrays (tested). Row-column probes: the
  same `DAS(iq, coords, rca.columns, rca.rows, grid, events)`. Element model, read
  from the probe for every array: an element at least twice as long as wide hears a
  point from its nearest point (the Field II RCA line-element model; treating bars as
  points put a shallow off-centre point 0.3 mm off, measured), a compact one from its
  centre, a lensed one (`RadialProfileTransducer` caps on a matrix or RCA) from its
  phase centre `element_lens_centers`, passed at `element_lens_delays` (path
  c·τ_c + |r − r_c|, both fitted once from the cap's own far field); in the y = 0
  plane of a linear/convex array these agree. Focused RCA sheets converge on a line.
- `must_param(probe, coords, event)` → `(fields, z_shift)` — MUST `param` fields
  (`fs, fc, c, pitch, width, kerf, Nelements, radius, t0, TXdelay`) for eSDIva data;
  `SIG = rf[e].T`; MUST pixel depth = eSDIva depth + `z_shift` (convex chord frame;
  convex pitch = chord). Linear and convex arrays only.
- One focused line: `DAS` with the event's `virtual_source_mm` (the focus) and
  `pixels_mm` a line of points, e.g. `[[0, 0, z] for z in depths]`.
- `envelope_db(data, vmin=None, axis=-1)` — envelope in dB, peak 0: |IQ| for complex
  data, Hilbert along `axis` (time/depth, last by default) for real RF.
- Doppler. **Doppler packet** = K beamformed IQ images of one region, one per shot
  (slow time on axis 0). `svd_clutter_filter(iq, n_tissue)` (Demené 2015) removes the
  tissue from those images, leaving the moving scatterers → `echo_center_frequency(iq,
  fs_depth)` with `fs_depth = c/(2·dz)` (mean frequency of the beamformed echo, read
  along depth; lower than nominal) →
  `kasai_velocity(iq, prf, f_echo)`, **positive v_z = along +z, away from the probe**;
  aliases beyond `c·prf/(4·f_echo)`. Power Doppler = `np.mean(np.abs(iq)**2, axis=0)`.

`t_offset_s` defaults to `0.0` and **stays there** for eSDIva RF: `coords["t0"]` is
already the beamforming reference. Use it only for foreign data (raw Field II
`calc_scat`, which still carries the two-way pulse lag) or a real system delay.

Compound coherently: Hilbert-transform each event's volume along the axial axis and
sum the complex IQ, then take the magnitude. Summing envelopes discards the phase
and blurs the result.

Receive apodization on a simulated array should usually be `"rect"` — element
directivity already tapers the aperture and a second window over-tapers it.
`coherence_weight=True` multiplies each voxel by its aperture coherence factor,
suppressing incoherent clutter; it is a display enhancement, so report plain DAS
numbers and treat CF as a ceiling.

## Imaging-study checklist

1. Set **both** `tx.impulse_response` and `rx.impulse_response` (2-cycle burst at
   `fc`) and drive with the bare excitation. Skipping them widens the PSF ~60 % and
   raises sidelobe clutter. The RF checkpoint fingerprint does **not** cover impulse
   responses — delete the store after changing the pulse model.
2. Derive PW/DW virtual sources per probe from the coverage rule: every corner of
   the reconstruction volume inside every event's cone. Never copy a virtual-source
   layout between probes.
3. Phantom: 5–10 scatterers per resolution cell, anechoic targets ≥ 3 PSF radii
   across, wires dim (≈ +10 dB) and far from contrast targets.
4. Preview with `sim.show(...)`, then run **one** event and inspect the speckle
   before launching the full sequence.
5. **Estimate the run time on the machine that will run it**, before committing:

   ```python
   from esdiva.utilities import estimate_sequence_runtime
   est = estimate_sequence_runtime(sim, positions_mm, n_emissions=n_angles * n_frames)
   ```

   It times short probes on subsets of the real phantom with the real probe and
   excitation, then projects. Cost is dominated by **scatterers × emissions**
   (patch count matters far less), and the constant is a property of the machine
   — cores, memory bandwidth, BLAS threading — so it varies by more than an order
   of magnitude between a laptop and a compute node. Never quote a timing
   measured elsewhere as the expected cost of someone's run; say which machine it
   came from. Probe with the largest fraction you can afford: cost per scatterer
   grows with cloud size before levelling off, so small subsets under-predict.
   Anything projected beyond a few hours wants `out_path=`.
6. Beamform with `t_offset_s=0.0` and each event's own `t0`.
7. Metrics: TGC estimated from speckle only, ROIs and margins scaled in PSF units
   (λz/D, not mm), plain DAS numbers, ~30 dB display window.

## Symptom → first suspect

| Symptom | First suspect |
|---|---|
| PSF wide, timing exact | missing impulse responses (checklist 1) |
| Iso-range sidelobe arcs | missing IRs or too-bright wire |
| Depth brightness banding | virtual-source coverage violated (checklist 2) |
| Anechoic target filled (≫ PSF-sized) | clutter floor — check the received spectrum |
| Point misplaced ~1 mm | delay-reference convention (beamform with each event's own `t0`) |
| Whole image deep-shifted | foreign RF (raw Field II `calc_scat`) still carrying the pulse lag — set `t_offset_s` |
| Metrics collapse on a new probe only | fixed-mm ROIs on a different PSF (checklist 7) |
| Velocities low by a few %, flat vs radius | centre frequency taken from channel RF, not beamformed |
| Doppler profile flattened at the vessel axis | out-of-plane averaging by an unfocused elevation aperture — real, not a bug |
