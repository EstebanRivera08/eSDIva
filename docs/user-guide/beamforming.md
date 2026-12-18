---
icon: lucide/scan-line
---

# DAS & MUST

`esdiva.beamforming` turns the RF of [Reception](reception.md) into images and
velocities with the standard pipeline: RF → IQ (`RF2IQ`) → delay-and-sum (`DAS`) →
envelope or Doppler. It takes the same `tx`, `rx` and `events` you simulated with, and
is compatible with MUST's conventions, so the data also goes straight into MUST or PyMUST.

![Plane-wave DAS image](../examples/expected/learn/09_ultrafast_das_1.png)

## Tools

| Function | Does | Learn |
|----------|------|-------|
| `RF2IQ(rf, coords, f_demod)` | Mix to baseband, low-pass, decimate: complex IQ, whose magnitude is the envelope and whose angle is the phase | [06](../examples/learn/06_rf_to_iq.md) |
| `IQ2RF(iq, coords)` | Back to real RF | |
| `DAS(data, coords, tx, rx, pixels_mm, events)` | Delay-and-sum of RF or IQ, any probe, any pixels | [09](../examples/learn/09_ultrafast_das.md), [12](../examples/learn/12_rca_psf.md) |
| `envelope_db(data)` | B-mode in dB, peak at 0 | |
| `svd_clutter_filter`, `echo_center_frequency`, `kasai_velocity` | Doppler: remove tissue, measure the echo frequency, estimate axial velocity | [11](../examples/learn/11_doppler_kasai.md) |
| `save_rf_hdf5(path, rf, coords)` (`esdiva.io`) | One HDF5 file with the timing fields USTB/MATLAB read | |

```python
from esdiva.beamforming import DAS, RF2IQ, envelope_db

iq, coords_iq = RF2IQ(rf, coords, tx.fc)                   # every channel to IQ
image, axes = DAS(iq, coords_iq, tx, rx, grid_mm, events)  # complex image (Nx, Ny, Nz)
bmode = envelope_db(image)
```

`DAS` takes the same `tx`, `rx` and `events` as `Reception` and reads everything else
from them:

- **Transmit time** from each event's `delays`: the first wave to reach the pixel. For
  a focused transmit, add the focus as `"virtual_source_mm"` to the event.
- **Receive aperture** from `fnum` and each element's own normal, so convex probes and
  sector grids work unchanged.
- **Element shape** from the probe: a long element (a row-column bar, the elevation of a
  linear array) is measured from its point nearest the pixel; a lens cap from its
  phase centre (`element_lens_centers`, see
  [the lens phase-centre example](../examples/features/lens_phase_center.md)).
- **Pixels**: a grid dict or any `(..., 3)` array of points (sector, line, single point).
- **Frames**: a leading axis on `data` (a Doppler packet) gives one image per frame;
  the delays are computed once.

IQ in gives a complex image whose phase is kept (the carrier is put back), so it can be
used for Doppler and coherent compounding.

## Time reference: `coords["t0"]`

`coords["t0"]` is set so that an echo **peaks** at its geometric round-trip time
`(|r − r_tx| + |r − r_rx|) / c`. The pulse takes about half its length to reach its
peak; that delay is already removed (`coords["pulse_center_lag_s"]` keeps its value,
do not subtract it again). A beamformer therefore reads the sample at
`(t_tx + t_rx − t0)·fs`, with no extra correction. This is what MUST's `dasmtx` expects
and what USTB stores as `initial_time`.

## MUST correspondence

`RF2IQ` and `DAS` follow the conventions of D. Garcia's
[MUST](https://www.biomecardio.com/MUST/) toolbox and of
[*So you think you can DAS?*](https://doi.org/10.1016/j.ultras.2020.106309) (Perrot et
al., Ultrasonics 2021), so a MUST user finds the same steps:

| MUST | eSDIva |
|------|--------|
| `getparam` | probe classes; `must_param` writes MUST's `param` from them |
| `txdelay` | `tx.compute_delays(focus_mm=…)` |
| `pfield` | `Emission(tx, monochromatic=True)` |
| `simus` | `Reception(tx, rx).sequence_rf(…)` |
| `genscat` | `make_phantom` |
| `rf2iq` | `RF2IQ` |
| `dasmtx` | `DAS` |
| `bmode` | `envelope_db` |
| `iq2doppler` | `kasai_velocity` |

Same role, not always the same numbers: only `dasmtx` and `DAS` are checked to agree.

To beamform eSDIva data in MUST or PyMUST, `must_param(probe, coords, event)` returns
the `param` fields and a depth shift; it converts the two conventions that differ
(the transmit delays as MUST's `TXdelay` and `t0`, and a convex array placed by its
chord instead of its centre element):

```python
import pymust
from esdiva.beamforming import must_param

fields, z_shift = must_param(probe, coords_iq, event)
param = pymust.utils.Param()
param.update(fields)
M = pymust.dasmtx(iq[0].T, x_m, z_m + z_shift, param.TXdelay, param)  # time along rows
```

On linear and convex arrays, `pymust.dasmtx` on eSDIva IQ gives the same image as `DAS`
(within 2 % of the peak, checked in the test suite). `must_param` accepts linear and
convex arrays only, as `dasmtx` does. The Field II calls are in
[Field II Correspondence](fieldii-correspondence.md).

Full signatures: [API → Beamforming](../api/beamforming.md).
