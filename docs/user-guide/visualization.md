---
icon: lucide/square-activity
---

# Visualization

eSDIva provides two visualization backends suited for different workflows.

<div class="grid cards" markdown>

-   :lucide-chart-area: **[2D Planes](2d-planes.md)**

    ---

    Matplotlib-based static plots. Orthogonal slice views (XZ, XY, YZ) for monochromatic fields and animated frame sequences for transient simulations.

-   :lucide-box: **[3D Volume](3d-volume.md)**

    ---

    Interactive PyVista isosurface rendering of the full pressure volume. Compose transducer geometry, pressure, and anatomy in one 3-D scene.

-   :lucide-layers: **[3D Planes](3d-planes.md)**

    ---

    Flat cross-section planes rendered in 3-D with PyVista. Useful for locating focal spots and visualising field cross-sections in anatomical context.

-   :lucide-sigma: **[Field: Volume Arithmetic](fields.md)**

    ---

    Add, subtract, square and move simulated volumes point by point: compounding, two-way beams, nonlinear (xAM) sheets.

</div>

---

## Quick reference

| Function | Backend | Use case |
|----------|---------|---------|
| `plot2D_pressure_slices` | Matplotlib | Monochromatic/transient 2-D orthogonal slices |
| `plot3D_pressure_vol` | PyVista | Interactive 3-D isosurfaces |
| `add_pressure_vol` | PyVista | Composable scene helper |
| `add_transducer_mesh` | PyVista | Transducer geometry overlay |
| `create_3Dvol_mesh` | PyVista | Build pressure mesh for composing |

## dB scale

Both backends support logarithmic display:

```python
from esdiva.plotting import plot2D_pressure_slices
plot2D_pressure_slices(p, x=x, y=y, z=z, db_scale=True, vmin=-40)
```

`vmin=-40` gives a standard 40 dB dynamic range, typical for beam pattern analysis.

## Composing 3-D scenes

Multiple PyVista helpers chain on the same plotter:

```python
import pyvista as pv
from esdiva.plotting import add_pressure_vol, add_transducer_mesh, create_3Dvol_mesh

pl = pv.Plotter()
mesh = create_3Dvol_mesh(coords["x"], coords["y"], coords["z"], p)
pl = add_pressure_vol(mesh, plotter=pl)
pl = add_transducer_mesh(tx.get_mesh(), plotter=pl)
pl.show()
```

`tx.add_to_plotter(pl)` draws the probe coloured by its apodization (or
`scalars="Delays"`) with its own colour bar; extra keywords (`cmap`, `opacity`,
`scalar_bar_args`) go to `add_mesh`. `plot3D_pressure_slices(..., plotter=pl,
show_fig=False)` adds a field's slices to the same scene; a field simulated on a
single plane draws that plane only.

See [Brain Atlas](brain-atlas.md) for adding anatomical overlays to these scenes.

## Dark scene style (renders and movies)

| | |
|---|---|
| ![3-D B-mode volume](../examples/expected/advanced/02_3d_phantom_volume/vermon_volume_3d.png) | ![Brain targeting](../examples/expected/features/brain_atlas_targeting_1.png) |

A dark look for 3-D figures and movies: dark blue-grey gradient, light text, smoothed
edges, and depth pointing down so the probe sits on top of its field. Five small pieces
in `esdiva.plotting`, composed like any PyVista scene:

```python
from esdiva import Field
from esdiva.plotting import add_db_volume, dark_scene, ease, fade_volume, look_at

scene = dark_scene(off_screen=True)                      # FXAA keeps GPU volumes fast
volume = add_db_volume(scene, Field(p_rms, coords))      # jet, 30 dB, see-through skirt
scene.add_mesh(tx.get_mesh(), color="#9aa4b2")
look_at(scene, focus_mm=(0, 0, 20), distance_mm=100, azimuth_deg=-55)
scene.screenshot("field.png")

scene.open_movie("orbit.mp4", framerate=24)              # a movie: change, then write
for k in range(96):
    fade_volume(volume, ease(k / 23))                    # fade in over the first second
    look_at(scene, (0, 0, 20), 100, azimuth_deg=-55 + 180 * ease(k / 95))
    scene.write_frame()
scene.close()
```

`add_db_volume` takes an amplitude (`quantity="amplitude"`, 20 log10) or a power
(`"power"`, 10 log10) on the field's own regular grid and draws it as an `ImageData`
volume: a fraction of a second per frame on the GPU, where a structured grid (what
`Field.to_mesh` returns) falls back to a renderer that takes minutes. `colorbar_args`
gives any other mesh's colour bar the same look.

