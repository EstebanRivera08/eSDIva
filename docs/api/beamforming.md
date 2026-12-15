---
icon: lucide/git-merge
---

# Beamforming

Delay-and-sum RF post-processing. `coords["t0"]` from a reception simulation is
already the beamforming reference — an echo peaks at its geometric round-trip time
— so no pulse-lag correction is needed here; `das_volume` additionally recovers
each event's transmit time reference. See the
[Reception user guide](../user-guide/reception.md#beamforming-note).

## das_volume

General Numba 3-D DAS (TX=RX). Each event carries `delays`/`apodization` plus a
`virtual_source_mm` (DW z<0 / focused z>0 / synthetic z≈0) or `angles_deg` (PW).

::: esdiva.beamforming.das_volume

## das_rca_volume

3-D DAS specialised for row-column (RCA) plane-wave sequences.

::: esdiva.beamforming.das_rca_volume

## DAS_focused_scanline

Single focused B-mode scan line.

::: esdiva.beamforming.DAS_focused_scanline

## envelope_db

Envelope detection and log compression to dB.

::: esdiva.beamforming.envelope_db

## RF2IQ

Baseband IQ demodulation of RF (mix, low-pass, decimate).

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
