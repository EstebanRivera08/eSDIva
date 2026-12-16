---
icon: lucide/waves
---

# Flow Simulation

Doppler does not measure a frequency shift inside one echo. It measures the
**phase an echo gains between emissions**, because the blood moved `v/PRF` in
between: a scatterer receding by `Δz` lengthens the round trip by `2Δz`, turning
the echo phase by `4π·f·Δz/c`. Every Doppler estimator there is stacks those
increments over an ensemble.

`sequence_rf` reproduces exactly that by taking **one scatterer cloud per
emission** — `(N_events, N_scat, 3)` instead of `(N_scat, 3)`.

```python
t = np.arange(n_events) / prf                        # slow-time, s
pos = pos0[None] + v_mm_s[None] * t[:, None, None]   # (N_events, N_scat, 3)
rf, coords = sim.sequence_rf(pos, amp, events, out_path="rf_store")
```

`ndim` disambiguates, so a static call is unchanged. eSDIva has no slow-time
clock of its own, and that is deliberate: because the trajectory is yours to
write, a pulsatile, cardiac, recirculating or decorrelating flow is no harder
than a constant one — the same call, a different array.

`amplitudes` may vary per event too, as `(N_events, N_scat)`. The scatterer count
is fixed across the sequence, so setting an amplitude to zero is how a scatterer
that has left the region of interest is retired — and how a contrast bubble is
destroyed. Checkpointing, resume and the config fingerprint all work unchanged;
the fingerprint hashes the positions by value, so two different flows cannot be
mixed into one store.

!!! note "What the model resolves"
    Scatterers are **frozen during each emission**. Motion is resolved at the
    event rate, so the RF carries the phase shift *between* emissions — exactly
    what a Doppler estimator reads — and not an intra-pulse frequency shift.
    Velocities of clinical interest move a small fraction of a wavelength during
    one pulse, which is why this is the standard flow model and the same
    boundary Field II works within.

## The two limits to design against

- **Aliasing.** The unambiguous axial velocity is `v_nyquist = c·PRF/(4·fc)`.
  Beyond it the inter-emission phase leaves ±π, and the estimate folds and
  reverses sign.
- **Beam-to-flow angle.** Only the axial component is visible: flow returns
  `v·cos θ`, and flow perpendicular to the beam returns nothing at all. A Doppler
  image of a perpendicular vessel is legitimately blank, so tilt the vessel and
  recover `v·cos θ` as your ground truth.

For a compounded sequence the two limits meet the depth limit in one design rule:

```
N_angles = PRF_max / PRF_doppler          PRF_max = c / (2·z_max)
```

You cannot fire again until the last echo is back, so every extra angle is paid
for out of the velocity range. Compounding is never free.

## From beamformed images to velocity

A **Doppler packet** is K beamformed IQ images of the same region, one per shot. Four
functions of `esdiva.beamforming` turn it into colour and power Doppler (the full
walk-through is [Learn 11](../examples/learn/11_doppler_kasai.md)):

```
RF channel data -> RF2IQ -> DAS (one image per shot) -> svd_clutter_filter -> kasai_velocity
                                                     -> echo_center_frequency ↗
```

```python
from esdiva.beamforming import DAS, RF2IQ, echo_center_frequency, kasai_velocity, svd_clutter_filter

iq_ch, coords_iq = RF2IQ(rf, coords, fc)                  # (K shots, E, Nt), every channel
images, axes = DAS(iq_ch[:, None], coords_iq, probe, probe, grid_mm, [event])  # (K, Nx, Ny, Nz)
iq = images[:, :, 0, :]                                   # the packet, (K, Nx, Nz)
fs_depth = c / (2 * dz_m)                                 # one depth step = 2·dz/c
f_echo = echo_center_frequency(iq, fs_depth)              # the beamformed echo's frequency
blood = svd_clutter_filter(iq, n_tissue=1)                # tissue removed from the K images
v_z = kasai_velocity(blood, prf, f_echo, c=c)             # colour Doppler, + = deeper
power = (abs(blood) ** 2).mean(axis=0)                    # power Doppler
```

- `svd_clutter_filter` removes the tissue from the images of the packet, leaving the
  moving scatterers (Demené et al. 2015). With still tissue, one component is enough.
- Use the measured `f_echo`, not the probe's nominal frequency: it is lower after
  pulse-echo filtering and delay-and-sum, and every velocity scales as 1/f.
- `DAS` puts the carrier phase back, so the beamformed IQ turns along depth like an
  RF echo: `echo_center_frequency` reads it with `fc=0`, and the depth step must keep
  `c/(2·dz)` above twice the echo frequency.
- Velocities alias beyond `v_max = c·prf/(4·f_echo)`.

## Worked example

![Doppler with Kasai](../examples/expected/learn/11_doppler_kasai_2.png)

The Doppler basics on two blocks of scatterers, one moving and one still
([Learn 11](../examples/learn/11_doppler_kasai.md)): the phase of one pixel turns from
image to image, Kasai turns it into a velocity map, and the estimate matches the truth.

<video controls muted loop playsinline preload="metadata" style="width:100%;max-width:560px;display:block;margin:0 auto">
  <source src="../../examples/expected/advanced/03_flow_doppler/video1_flow.mp4" type="video/mp4">
</video>

One acquisition, three readings of it: the B-mode where the blood is all but
invisible, the colour Doppler map built from the same frames, and the velocity
profile across the vessel.

| Figure | Study |
|--------|-------|
| ![Ultrafast compound Doppler](../examples/expected/advanced/03_flow_doppler/bercoff_arms.png) | [Ultrafast compound Doppler](../examples/advanced/03_flow_doppler.md) — a replication of Bercoff *et al.* (2011) against a known velocity field |

Full signature: [API → Reception](../api/reception.md).
