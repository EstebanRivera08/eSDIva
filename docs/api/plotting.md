---
icon: lucide/square-activity
---

# Plotting

2-D Matplotlib and 3-D PyVista visualization. All PyVista helpers accept
`plotter=` to compose several objects in one scene. See the
[Visualization user guide](../user-guide/visualization.md).

## Element diagnostic

::: esdiva.plotting.visualize_element

## 2-D (Matplotlib)

::: esdiva.plotting.plot2D_pressure_slices

::: esdiva.plotting.plot2D_transient_slices

::: esdiva.plotting.plot2D_pressure_plane

## 3-D (PyVista)

High-level renderers that open a ready-to-show `pv.Plotter`.

::: esdiva.plotting.plot3D_pressure_vol

::: esdiva.plotting.plot3D_pressure_slices

::: esdiva.plotting.plot3D_transient_slices

## PyVista scene helpers

Composable `add_*` helpers — each takes a `plotter=` and returns it, so scenes are
built up one object at a time (pressure, transducer, STL, atlas regions, markers).

::: esdiva.plotting.add_pressure_vol

::: esdiva.plotting.add_transducer_mesh

::: esdiva.plotting.add_3D_vol

::: esdiva.plotting.add_2D_image

::: esdiva.plotting.add_regions_mesh

::: esdiva.plotting.add_stl_mesh

::: esdiva.plotting.add_markers

## Dark scene style

A dark look for 3-D renders and movies, depth pointing down. See the
[Visualization user guide](../user-guide/visualization.md#dark-scene-style-renders-and-movies).

::: esdiva.plotting.dark_scene

::: esdiva.plotting.add_db_volume

::: esdiva.plotting.look_at

::: esdiva.plotting.fade_volume

::: esdiva.plotting.ease

::: esdiva.plotting.colorbar_args

## PyVista mesh builders

Turn raw arrays or files into PyVista meshes for use with the helpers above.

::: esdiva.plotting.create_3Dvol_mesh

::: esdiva.plotting.create_2Dimage_mesh

::: esdiva.plotting.load_mesh_from_stl

## Export

::: esdiva.plotting.save_pyvista_screenshot

::: esdiva.plotting.save_pyvista_movie

::: esdiva.plotting.save_matplotlib_animation
