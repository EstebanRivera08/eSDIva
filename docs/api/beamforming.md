---
icon: lucide/git-merge
---

# Beamforming

```
RF channel data -> RF2IQ (along time) -> DAS -> beamformed IQ images
```

The `DAS` and `RF2IQ` functions were inspired by the work of D. Garcia and colleagues on the [MUST](https://www.biomecardio.com/MUST/) toolbox and in the paper [*So you think you can DAS?*](https://doi.org/10.1016/j.ultras.2020.106309) (Perrot et al., Ultrasonics 2021).

`coords["t0"]` from a reception simulation is already the beamforming reference — an
echo peaks at its geometric round-trip time — so no pulse-lag correction is needed.
`RF2IQ` returns the IQ with its `coords` (now holding `fc`), which `DAS` needs to put
back the carrier phase at each read time. See the
[Reception user guide](../user-guide/reception.md#beamforming-note).

## DAS

General Numba 3-D DAS, RF or IQ in, with the same `tx` and `rx` arrays as `Reception`
(TX and RX may differ). Each event carries the `delays`/`apodization` it was fired
with (default: one event from `tx`); a focused transmit also gives its focus as
`virtual_source_mm`. Pixels: a grid dict or any `(..., 3)` array of points; a leading
frame axis gives one image per frame (a Doppler packet).

::: esdiva.beamforming.DAS

## DAS_focused_scanline

Single focused B-mode scan line.

::: esdiva.beamforming.DAS_focused_scanline

## envelope_db

Envelope detection and log compression to dB.

::: esdiva.beamforming.envelope_db

## RF2IQ

Baseband IQ demodulation of RF along time (mix, low-pass, decimate); returns the IQ
and its `coords`.

::: esdiva.beamforming.RF2IQ

## IQ2RF

Up-mix baseband IQ back to real RF.

::: esdiva.beamforming.IQ2RF

## svd_clutter_filter

Remove tissue from a Doppler packet (SVD, Demené et al. 2015).

::: esdiva.beamforming.svd_clutter_filter

## echo_center_frequency

Mean frequency of a complex echo, from the lag-one phase step.

::: esdiva.beamforming.echo_center_frequency

## kasai_velocity

Axial velocity from the slow-time lag-one autocorrelation (Kasai 1985).

::: esdiva.beamforming.kasai_velocity

## must_param

Since MUST (and its Python port PyMUST) is a good alternative and its beamforming builds
on years of research and experience, this function translates eSDIva's parameters into
the way MUST handles them.

```python
import pymust
from esdiva.beamforming import RF2IQ, must_param

iq, coords_iq = RF2IQ(rf, coords, fc)               # or pymust.rf2iq on rf[e].T
fields, z_shift = must_param(probe, coords_iq, event)
param = pymust.utils.Param()
param.update(fields)
M = pymust.dasmtx(iq[0].T, x, z + z_shift, param.TXdelay, param)   # x, z in m
```

::: esdiva.beamforming.must_param
