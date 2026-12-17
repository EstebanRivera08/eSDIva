---
icon: lucide/layers
---

# Field: Volume Arithmetic

[`Field`][esdiva.fields.Field] wraps a simulated volume with its coordinates so you can
compute with volumes as with numbers: `a + b`, `a - b`, `a * b`, `a ** 2`,
`np.sqrt(a)`, point by point. The result is again a `Field` on the same grid. Any scalar
volume works: an `Emission` pressure field, a `DAS` image or PSF, an intensity map.

```python
from esdiva import Field

p, coords = Emission(tx, fs=fs, excitation=burst)(grid)   # signed p(t, x, y, z)
f = Field(p, coords)                                       # coords from Emission or DAS
```

## Example: a nonlinear sound sheet from three linear fields

Cross-amplitude modulation (xAM, [Advanced study 1](../examples/advanced/01_rca_xam_sound_sheet.md))
fires two plane waves tilted toward each other three times: both together (TX1), the
left one alone (TX2), the right one alone (TX3). eSDIva simulates the three linear
pressure fields; the rest is `Field` arithmetic.

```python
def emit(mask):
    cols.apodization = mask.astype(float)       # same delays, so one shared time axis
    p, coords = Emission(cols, fs=FS, excitation=burst)(grid)
    return Field(p, coords)

tx1, tx2, tx3 = emit(left | right), emit(left), emit(right)

tissue = tx1 - tx2 - tx3                        # linear echo: superposition, cancels to 0
bubble = tx1**2 - tx2**2 - tx3**2               # echo ∝ p²: (p_L + p_R)² − p_L² − p_R² = 2·p_L·p_R
sheet = np.sqrt((bubble**2).mean(axis=0))       # RMS over time, still a Field (Nx, Ny, Nz)
```

Tissue scatters linearly, so its three echoes cancel. A microbubble's echo also grows
with the square of the local pressure, so `2·p_L·p_R` survives, and only where both
waves pass at the same instant: a thin sheet along the bisector. The square is a model
of the bubble response, applied point by point; no nonlinear propagation is simulated.

![Linear field, xAM sheet, swept sheet and lateral profiles](../examples/expected/advanced/01_rca_xam_sound_sheet/step2_sheet_and_sweep.png)

The third panel sweeps the sheet without simulating again: each position is the same
`Field` moved sideways and added as power (next section).

## Moving and combining on one grid

The medium is homogeneous, so a field moves rigidly with the probe that made it: move
the result instead of simulating the moved probe again.

```python
canvas = Field.canvas(grid)                       # one common grid, the same dict Emission takes
moved = f.transform(T)                            # the same 4×4 as tx.transform(T), mm
total = sum(v.transform(T).resample(canvas) ** 2 for v, T in views)   # put each on the canvas, add
```

Two fields on the same grid combine directly. On different grids, `a + b` first resamples
`b` onto `a`'s grid; `resample(canvas)` makes the common grid explicit.

| You want | Write | Why |
|---|---|---|
| Views **fired at different times** (tilted probes, a swept sheet, power Doppler) | `sum(v ** 2 for v in views)` | Separate firings do not interfere: **power** adds. |
| One **coherent wavefront** (fired together) | `sum(views)` on **signed** transient frames | Pressures add. A monochromatic `\|P\|` has lost its phase: never add it as coherent. |
| The **two-way** (pulse-echo) CW beam | `tx_field * rx_field` | Transmit and receive act in sequence: amplitudes multiply. |
| A **difference map** | `a - b` | Point-by-point comparison. |

Two checks decide whether the result is right:

- **Simulate each view wider than the canvas.** Where a moved view does not reach,
  `resample` returns 0, which looks like a real dropout.
- **Sample at λ/3 or finer.** `resample` interpolates trilinearly: on a λ/3 grid a moved
  field matches the re-simulated probe to ~2 % of peak beyond the near field (32-element
  5 MHz array tilted 15°). A shift by a whole number of grid steps is exact.

## NumPy on a field

Element-wise NumPy functions keep the `Field`: `np.abs(f)`, `np.sqrt(f)`, `np.log10(f)`,
`np.maximum(a, b)`. Over **time** of a transient, `f.mean(axis=0)`, `f.max(axis=0)` (peak
pressure), `f.min(axis=0)` (peak rarefaction) and `f.sum(axis=0)` also stay a `Field`;
without `axis` they return one number. For anything else, `np.asarray(f)` gives the raw
samples, and `f.coords` their coordinates.

## Drawing

- `f.show()`: 3-D render (`time_index=` picks a frame of a transient).
- `f.add_to(plotter)`: add to a scene you are building; call `plotter.show()` last.
- `f.to_mesh()`: the PyVista mesh, with the pose applied (a rotated field tilts).

Full signature: [API → Fields](../api/fields.md).
