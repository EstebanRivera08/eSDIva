"""Plotting module for 2D and 3D pressure field visualization."""

from .element import visualize_element
from .export_utils import (
    save_matplotlib_animation,
    save_pyvista_movie,
    save_pyvista_screenshot,
)
from .plane_utils import AXIS_IDX, PLANE_META, PlaneSpec, parse_planes
from .plotting2D import (
    plot2D_planes,
    plot2D_pressure_plane,
    plot2D_pressure_slices,
    plot2D_transient_slices,
)
from .plotting3D import (
    plot3D_pressure_slices,
    plot3D_pressure_vol,
    plot3D_transient_slices,
)
from .plotting_pyvista import (
    add_2D_image,
    add_3D_vol,
    add_markers,
    add_pressure_vol,
    add_regions_mesh,
    add_stl_mesh,
    add_transducer_mesh,
)
from .scene_style import (
    add_db_volume,
    colorbar_args,
    dark_scene,
    ease,
    fade_volume,
    look_at,
)
from .pyvista_functions import (
    create_2Dimage_mesh,
    create_3Dvol_mesh,
    load_mesh_from_stl,
)

__all__ = [
    # Export utilities
    "save_matplotlib_animation",
    "save_pyvista_screenshot",
    "save_pyvista_movie",
    # Plane utilities
    "AXIS_IDX",
    "PLANE_META",
    "PlaneSpec",
    "parse_planes",
    # Element diagnostic
    "visualize_element",
    # 2D matplotlib plotting functions
    "plot2D_planes",
    "plot2D_pressure_plane",
    "plot2D_pressure_slices",
    "plot2D_transient_slices",
    # 3D pyvista plotting functions
    "plot3D_pressure_slices",
    "plot3D_pressure_vol",
    "plot3D_transient_slices",
    # pyvista helper functions
    "add_2D_image",
    "add_3D_vol",
    "add_markers",
    "add_pressure_vol",
    "add_regions_mesh",
    "add_stl_mesh",
    "add_transducer_mesh",
    # dark scene style for 3-D renders and movies
    "add_db_volume",
    "colorbar_args",
    "dark_scene",
    "ease",
    "fade_volume",
    "look_at",
    # pyvista mesh creation functions
    "create_2Dimage_mesh",
    "create_3Dvol_mesh",
    "load_mesh_from_stl",
]
