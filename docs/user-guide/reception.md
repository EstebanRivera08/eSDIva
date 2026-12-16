---
icon: lucide/activity
---

# Reception (RF)

Reception computes the **pulse-echo RF** scattered by point targets back onto the
receive elements — the raw channel data a scanner would digitise. It is the basis
for PSF, phantom, FMC, and sequence (PW/DW) imaging studies, and matches Field II
to correlation 0.991–0.9999 while running **40–70× faster** than Field II
`calc_scat_multi` (128-element linear and 55×55 matrix, 1k–100k scatterers).

One class, `Reception`, does everything; its `method` selector picks how the two-way
SIR is evaluated (speed only — all give the same RF):

- **`None`** (default) — pick the measured-faster path per call: `"temporal"` for a
  lossless, single-drive, summed RF, `"spectral"` when a frequency transfer function is
  unavoidable (attenuation, a per-element drive, or the per-scatterer PSF).
- **`"spectral"`** — the two-way spectrum `H_TX·H_RX` from the closed-form
  SIR spectrum, evaluated only on the pulse's band; fastest with attenuation or
  per-element drives.
- **`"temporal"`** (= `"sdi"`) / **`"fst"`** / **`"auto"`** — sampled
  Tupholme-Stepanishen SIRs, convolved in time over each scatterer's short echo support
  and placed at its arrival sample (no FFT); fastest for lossless, single-drive runs.
  With attenuation or per-element drives it falls back to a full-window FFT.
- **`ReceptionPaired`** (separate class) — exact but slow pedagogic reference (warns on construction).

Every method supports a global `(L,)` or per-element `(L, E)` excitation, a soft baffle
(`tx.baffle` / `rx.baffle = "soft"`) and attenuation along the round trip transducer
centre → scatterer → receive-element centre.

```python
from esdiva.reception import Reception

sim = Reception(tx, rx, fs=200e6, c=1540)             # separate TX / RX transducers
rf, coords = sim.pulse_echo_rf(scatterer_pos_mm, scatterer_amp)   # (Erx, Nt)
```

The physics: the pulse-echo signal is `v_pe ⊛ h_tx ⊛ h_rx`, with the excitation
and TX/RX impulse responses carrying the band-limited pulse (same convention as
Field II — no explicit derivative applied).

## Algorithmic flow

```mermaid
flowchart LR
    TX[TX transducer] --> R[Reception<br/>fs · c · method]
    RX[RX transducer] --> R
    R --> M{method}
    M -->|spectral| SP["closed-form H_TX·H_RX<br/>in-band only · no FFT"]
    M -.->|ReceptionPaired · pedagogic| PA[16 corner deltas / pair<br/>splat drive]
    M -->|temporal / fst / auto| CV[sample SIRs<br/>place short echoes]
    SP --> API
    PA --> API
    CV --> API
    subgraph API[entry methods]
      P1[pulse_echo_rf]
      P2[sequence_rf · PW/DW]
      P3[synthetic_aperture_rf · FMC]
      P4[scan_focusline]
    end
    API --> RF[rf Erx×Nt, coords]
```

## Entry methods

| Method | Purpose | Returns |
|--------|---------|---------|
| `pulse_echo_rf` | Single transmit; core call. `per_scatterer=True` → PSF | `(Erx, Nt)` / `(P, Erx, Nt)` |
| `sequence_rf` | PW/DW event sweep; `out_path=` checkpoints each event; moving scatterers | `(Nevt, Erx, Nt)` |
| `synthetic_aperture_rf` | FMC — per-element transmit basis | `(Etx, Erx, Nt)` |
| `scan_focusline` | One focused B-mode line, RX summed in-kernel | `(Nt,)` |

The `method=` flag (`spectral` / `temporal` / `fst` / `sdi` / `auto`) only trades
speed — all produce the same RF. `ReceptionPaired` is a slow pedagogic reference and warns
on construction.

## Studies at a glance

What you are simulating decides which call you make and which rules matter.

| Study | Call | Page |
|-------|------|------|
| **PSF** — one target's response, resolution and sidelobes | `pulse_echo_rf(pts, per_scatterer=True)` | [PSF Simulation](psf-simulation.md) |
| **Phantom** — speckle, contrast, B-mode imaging | `sequence_rf(pos, amp, events, out_path=…)` | [Phantom Simulation](phantom-simulation.md) |
| **Flow** — Doppler, decorrelation, moving media | `sequence_rf(pos_per_event, amp, events)` | [Flow Simulation](flow-simulation.md) |

!!! tip "`sequence_rf` is the recommended entry point for any phantom study"
    Static or moving, one event or a thousand. The same RF is reachable by
    looping `pulse_echo_rf` by hand — identical physics — but only `sequence_rf`
    carries the on-disk checkpointing that lets a killed run resume, the config
    fingerprint that refuses to mix incompatible data, `checkpoint_chunks=` for
    bounding loss inside one event, and `t0_per_event` gathered for the
    beamformer. Reserve `pulse_echo_rf` for a single acquisition or a PSF map.

## Scatterers in, RF out

Positions are `(N_scat, 3)` in mm with `(N_scat,)` amplitudes; a grid dict (the
same `x_extent`/`dx` form emission uses) instead gives a regular lattice of unit
point targets. For tissue, draw them randomly:

```python
from esdiva.utilities import make_phantom

pos, amp = make_phantom(extents_mm, n=20000, echogenicity_map=my_map)
rf, coords = sim.pulse_echo_rf(pos, amp)
```

A third shape unlocks motion: `(N_events, N_scat, 3)` gives every emission its
own cloud, which is what makes flow and Doppler possible — see
[Flow Simulation](flow-simulation.md).

!!! warning "Lattice ≠ phantom"
    A periodic grid of scatterers gives *coherent* echoes (PSF maps), not
    speckle. Use `make_phantom` for speckle statistics.

## Preview the setup

`sim.show(scatterer_positions_mm, amplitudes)` renders TX/RX meshes and the
scatterer cloud in 3-D — run it before a long simulation.

![Dual-probe pulse-echo setup](assets/dualprobe_setup.png)

## Examples

| Figure | Study |
|--------|-------|
| ![Lateral PSF](../examples/expected/learn/07_psf_monoelement_1.png) | [Point spread function](../examples/learn/07_psf_monoelement.md) |
| ![FMC](../examples/expected/learn/13_full_matrix_capture_1.png) | [Full Matrix Capture](../examples/learn/13_full_matrix_capture.md) |
| ![Phantom B-mode](../examples/expected/learn/10_speckle_phantom_2.png) | [Speckle phantom](../examples/learn/10_speckle_phantom.md) |

## Beamforming note

`coords["t0"]` is the **beamforming time reference**, not the instant of the first
RF sample: it is set so a scatterer's echo peaks at its geometric round-trip time
`(|p − r_tx| + |p − r_rx|)/c`. Any beamformer — `DAS` or
your own — therefore reads the sample at `(t_tx + t_rx − t0)·fs` with no further
correction.

This is the same contract USTB puts in `initial_time` and MUST's `dasmtx` assumes,
so RF exported with [`save_rf_hdf5`][esdiva.io.save_rf_hdf5] drops into those
workflows unchanged. Getting there costs one shift: the band-limited two-way pulse
peaks about half its length after the geometric arrival, and that lag is subtracted
from `t0` at simulation time. It stays in `coords["pulse_center_lag_s"]` as
provenance — **already applied**, so adding it again biases the image deep by
`c·lag/2` (≈0.5 mm for a 2-cycle 5 MHz pulse model).

`t_offset_s` on the DAS beamformers defaults to `0.0`; use it only for RF from
elsewhere whose time axis is not referenced this way (raw Field II `calc_scat`
output still carries the lag) or to inject a system delay.

### From RF to images

```python
from esdiva.beamforming import DAS, RF2IQ

iq, coords_iq = RF2IQ(rf, coords, tx.fc)                 # every channel to IQ, along time
image, axes = DAS(iq, coords_iq, tx, rx, grid_mm, events, fnum=1.5)   # complex IQ image
bmode_db = 20 * np.log10(np.abs(image) / np.abs(image).max())
```

`DAS` takes the same `tx` and `rx` arrays as `Reception`, reads the transmit time
from the delays you fired with (a focused transmit also gives its focus as
`virtual_source_mm`), judges the receive F-number from each element's normal (so
convex probes and sector grids work), measures paths to the nearest point of a bar
on row-column probes (`rca.columns`, `rca.rows`), and takes a grid dict or any array
of pixel positions. The `DAS` and `RF2IQ` functions were inspired by the work of D. Garcia and colleagues on the [MUST](https://www.biomecardio.com/MUST/) toolbox and in the paper [*So you think you can DAS?*](https://doi.org/10.1016/j.ultras.2020.106309) (Perrot et al., Ultrasonics 2021).
