---
icon: lucide/activity
---

# Reception (RF)

`Reception` computes the **pulse-echo RF**: what each receive element records after a
transmit, from point scatterers in the medium. This is the raw channel data a scanner
digitises. `esdiva.beamforming` then turns it into images and velocities.

```python
from esdiva.reception import Reception

sim = Reception(tx, rx, fs=100e6, c=1540)             # rx = tx.copy() for a classic probe
rf, coords = sim.pulse_echo_rf(pos_mm, amp)           # one transmit      → (Erx, Nt)
rf, coords = sim.sequence_rf(pos_mm, amp, events)     # several transmits → (Nevt, Erx, Nt)
```

Physics: a scatterer at `r` with amplitude `a` sends back `a · v_pe ⊛ h_tx(r, t) ⊛
h_rx(r, t)`, and each element adds the echoes of all scatterers (single scattering, no
echo of an echo). `v_pe` is the excitation convolved with the transmit and receive
impulse responses; as in Field II, no explicit time derivative is added. So set
`tx.impulse_response` and `rx.impulse_response`: they shape the pulse, and with it the
resolution ([PSF Simulation](psf-simulation.md)).

## Algorithmic flow

```mermaid
flowchart LR
    TX[TX transducer<br/>delays · apodization] --> R[Reception<br/>fs · c · alpha0]
    RX[RX transducer] --> R
    S[scatterers<br/>positions · amplitudes] --> R
    R --> M{SIR source}
    M -->|spectral| SP["closed-form H_TX·H_RX<br/>on the pulse band"]
    M -->|temporal| TE["sampled h_tx, h_rx<br/>each echo placed in time"]
    SP --> RF[RF Erx×Nt, coords]
    TE --> RF
    RF --> IQ[RF2IQ] --> D[DAS] --> B[envelope_db · Doppler]
```

## Entry methods

| Method | What it fires | Returns | Learn |
|--------|---------------|---------|-------|
| `pulse_echo_rf` | the probe's current delays; `per_scatterer=True` gives one RF per target (PSF) | `(Erx, Nt)` | [05](../examples/learn/05_pulse_echo_rf.md), [07](../examples/learn/07_psf_monoelement.md) |
| `sequence_rf` | a list of events (plane / diverging waves), static or moving scatterers | `(Nevt, Erx, Nt)` | [09](../examples/learn/09_ultrafast_das.md), [11](../examples/learn/11_doppler_kasai.md) |
| `synthetic_aperture_rf` | one element at a time (full matrix capture) | `(Etx, Erx, Nt)` | [13](../examples/learn/13_full_matrix_capture.md) |
| `scan_focusline` | one focused line, focused again on receive | `(Nt,)` beamformed RF | [08](../examples/learn/08_psf_multielement.md) |

For any run longer than a few seconds, use `sequence_rf` with `out_path=`: each event is
written to disk, a stopped run resumes where it left off, and a changed setup is refused
instead of mixed in.

| Study | Call | Page |
|-------|------|------|
| **PSF**: resolution and sidelobes | `pulse_echo_rf(pts, per_scatterer=True)` | [PSF Simulation](psf-simulation.md) |
| **Phantom**: speckle, contrast, B-mode | `sequence_rf(pos, amp, events, out_path=…)` | [Phantom Simulation](phantom-simulation.md) |
| **Flow**: Doppler, moving media | `sequence_rf(pos_per_event, amp, events)` | [Flow Simulation](flow-simulation.md) |

## Scatterers

- `(N, 3)` positions in mm with `(N,)` amplitudes: wires, cysts, tissue.
- A grid dict (the `x_extent`/`dx` form of [Simulation](simulation.md)): a regular
  lattice of unit targets, for PSF maps. A lattice echoes coherently; it does **not**
  make speckle.
- `(Nevt, N, 3)`: one cloud per event, so the medium moves between transmits (flow).

For tissue, draw random scatterers with `make_phantom(extents_mm, n, echogenicity_map)`
(`esdiva.utilities`), as in [Learn 10](../examples/learn/10_speckle_phantom.md).
Check the setup in 3-D before a long run with `sim.show(pos_mm, amp)`:

![Dual-probe pulse-echo setup](assets/dualprobe_setup.png)

## SIR source: spectral or temporal

Both give the same RF; `method` only changes the speed.

- `"spectral"`: the closed-form spectrum `H_TX·H_RX`, computed only on the pulse's
  frequencies. Fastest when a frequency response is needed anyway: attenuation
  (`alpha0`), one drive per element `(L, E)`, or `per_scatterer=True`.
- `"temporal"` (= `"sdi"`), `"fst"`, `"auto"`: the sampled `h_tx` and `h_rx`; each
  scatterer's short echo is computed and placed at its arrival time, with no FFT.
  Fastest for a lossless run with one drive for all elements.

The default `method=None` picks the faster one for each call.

## From RF to images

`RF2IQ` → `DAS` → `envelope_db` turns this RF into images, and Doppler tools turn image
packets into velocities: see [DAS & MUST](beamforming.md).

Full signatures: [API → Reception](../api/reception.md) ·
[API → Beamforming](../api/beamforming.md).
