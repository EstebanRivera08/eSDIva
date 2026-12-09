"""A dark look for 3-D pictures and movies of ultrasound fields.

Dark blue-grey background, light text, smooth edges, and depth pointing DOWN, so the
probe sits on top of its field as on a scanner screen. A picture takes four lines:

    scene = dark_scene(off_screen=True)                 # an empty dark scene
    add_db_volume(scene, Field(p_rms, coords))          # the field, in dB
    look_at(scene, focus_mm=(0, 0, 20), distance_mm=100, azimuth_deg=-55)
    scene.screenshot("field.png")

A movie is the same scene, changed a little before each frame:

    scene.open_movie("orbit.mp4", framerate=24)
    for k in range(96):                                  # 4 s at 24 frames per second
        look_at(scene, (0, 0, 20), 100, azimuth_deg=-55 + 180 * ease(k / 95))
        scene.write_frame()
    scene.close()

The scene is an ordinary PyVista plotter, so a probe, points or surfaces are added
with ``scene.add_mesh`` as usual; `colorbar_args` gives their colour bars the same look.
"""

from __future__ import annotations

import numpy as np
import pyvista as pv
from pyvista.plotting.utilities.gl_checks import uses_egl

__all__ = [
    "INK",
    "BACKGROUND",
    "OUTLINE",
    "dark_scene",
    "colorbar_args",
    "look_at",
    "ease",
    "add_db_volume",
    "fade_volume",
]

INK = "#f2f4f7"
"""Colour for text on the dark background (titles, labels, colour bars)."""

BACKGROUND = ("#0b0e13", "#1d2433")
"""The two colours of the background, bottom then top."""

OUTLINE = "#3a4456"
"""Colour for thin outlines (a box around a volume) that should stay in the background."""


def dark_scene(window_size=(1280, 720), off_screen=False) -> pv.Plotter:
    """Start an empty scene with the dark background and smooth edges.

    Parameters
    ----------
    window_size : tuple[int, int], default: (1280, 720)
        Width and height of the picture, in pixels.
    off_screen : bool, default: False
        True to make pictures or movies without opening a window.

    Returns
    -------
    pyvista.Plotter
        The empty scene: add meshes and volumes to it, then show or save it.

    Notes
    -----
    Edges are smoothed with FXAA, a filter applied to the finished picture. The other
    smoothing PyVista offers (SSAA) blocks the graphics card from drawing volumes, and
    a large volume then takes minutes per picture instead of a fraction of a second.
    Headless VTK builds (OSMesa/EGL, e.g. on a server) cannot do FXAA; there the edges
    are simply left unsmoothed rather than falling back to SSAA.
    """
    scene = pv.Plotter(window_size=list(window_size), off_screen=off_screen)
    scene.set_background(BACKGROUND[0], top=BACKGROUND[1])
    if not uses_egl():
        scene.enable_anti_aliasing("fxaa")
    return scene


def colorbar_args(title: str, fmt: str = "%.0f") -> dict:
    """Give a colour bar the dark-scene look: on the right, with light text.

    Use it wherever PyVista asks for colour-bar settings, for example
    ``scene.add_mesh(points, scalars="echo (dB)", scalar_bar_args=colorbar_args("echo (dB)"))``.

    Parameters
    ----------
    title : str
        Text above the bar; include the unit, e.g. ``"p_rms (dB)"``.
    fmt : str, default: "%.0f"
        How the numbers are written: ``"%.0f"`` whole numbers, ``"%.1f"`` one decimal.

    Returns
    -------
    dict
        The settings, to pass as ``scalar_bar_args``.
    """
    return {
        "title": title,
        "color": INK,
        "vertical": True,
        "position_x": 0.84,
        "position_y": 0.2,
        "height": 0.6,
        "width": 0.06,
        "title_font_size": 22,
        "label_font_size": 18,
        "n_labels": 5,
        "bold": True,
        # Full colours: by default PyVista fades a volume's bar with its opacity.
        "use_opacity": False,
        "fmt": fmt,
    }


def look_at(scene, focus_mm, distance_mm, azimuth_deg, elevation_deg=25.0) -> None:
    """Place the camera: look at a point from a distance, depth pointing down.

    Parameters
    ----------
    scene : pyvista.Plotter
        The scene whose camera moves.
    focus_mm : tuple[float, float, float]
        The point looked at, ``(x, y, z)`` in mm, e.g. the middle of the field.
    distance_mm : float
        How far the camera is from that point, in mm. Larger shows more.
    azimuth_deg : float
        Where the camera stands around the depth axis, in degrees. Changing it a
        little every frame turns the camera around the field.
    elevation_deg : float, default: 25.0
        How much the camera looks down on the field, in degrees: 0 is a side view,
        90 looks straight down through the probe.
    """
    azimuth, elevation = np.deg2rad(azimuth_deg), np.deg2rad(elevation_deg)
    # Depth (+z) points down on screen, so "above" the field is toward smaller z.
    view = np.array(
        [
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            -np.sin(elevation),
        ]
    )
    focus = np.asarray(focus_mm, dtype=float)
    scene.camera.focal_point = tuple(focus)
    scene.camera.position = tuple(focus + distance_mm * view)
    scene.camera.up = (0, 0, -1)


def ease(t: float) -> float:
    """Turn progress 0 -> 1 into a smooth move that starts and ends gently.

    Use it for camera turns and fades in a movie: ``ease(k / (n - 1))`` at frame ``k``
    of ``n`` goes from 0 to 1 without a jolt at either end.

    Parameters
    ----------
    t : float
        Progress, 0 at the start and 1 at the end (values outside are clipped).

    Returns
    -------
    float
        Smoothed progress, from 0 to 1.
    """
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def add_db_volume(
    scene,
    field,
    *,
    quantity="amplitude",
    db_range=30.0,
    cmap="jet",
    opacity=(0.0, 0.0, 0.01, 0.03, 0.08, 0.2),
    title=None,
    show_scalar_bar=True,
):
    """Draw a `Field` as a see-through cloud, coloured in dB below its peak.

    Parameters
    ----------
    scene : pyvista.Plotter
        The scene to draw into, e.g. from `dark_scene`.
    field : Field
        What to draw: a pressure amplitude (p_rms, an envelope) or a power, on the grid
        it was computed on.
    quantity : {"amplitude", "power"}, default: "amplitude"
        Say which one it is, so dB are counted right: 20·log10 for an amplitude,
        10·log10 for a power.
    db_range : float, default: 30.0
        How many dB below the peak are shown; weaker values are left out.
    cmap : str, default: "jet"
        Colour map (any Matplotlib name).
    opacity : sequence of float
        How solid the cloud is, from the weakest shown value to the peak (0 invisible,
        1 solid). The default keeps the weak parts faint so the strong core shows
        through them; raise the last values for a more solid look.
    title : str, optional
        Colour-bar title. Default: the field's name followed by ``(dB)``.
    show_scalar_bar : bool, default: True
        Draw the colour bar.

    Returns
    -------
    pyvista.Actor
        The drawn volume, e.g. to fade it with `fade_volume`.

    Raises
    ------
    ValueError
        If `quantity` is neither ``"amplitude"`` nor ``"power"``, or if the field has
        been moved with ``Field.transform`` (resample it onto a canvas first).

    Notes
    -----
    The volume is built as a regular grid (`pyvista.ImageData`), which the graphics card
    draws in a fraction of a second. A moved field is no longer on such a grid: bring it
    back with ``field.resample(Field.canvas(grid))`` and draw that.
    """
    if quantity not in ("amplitude", "power"):
        raise ValueError(f"quantity must be 'amplitude' or 'power', got {quantity!r}.")
    if getattr(field, "_mesh", None) is not None or not np.allclose(
        getattr(field, "_transform", np.eye(4)), np.eye(4)
    ):
        raise ValueError(
            "add_db_volume draws a field on its own grid; this one has been moved. "
            "Resample it onto a canvas first: field.resample(Field.canvas(grid))."
        )
    x, y, z = (np.asarray(field.coords[a], dtype=float) for a in "xyz")
    step = [float(a[1] - a[0]) if a.size > 1 else 1.0 for a in (x, y, z)]
    image = pv.ImageData(
        dimensions=field.data.shape, spacing=step, origin=(x[0], y[0], z[0])
    )
    factor = 20.0 if quantity == "amplitude" else 10.0
    level_db = factor * np.log10(np.abs(field.data) / np.abs(field.data).max() + 1e-30)
    name = title or f"{field.scalars} (dB)"
    image[name] = np.clip(level_db, -db_range, 0.0).ravel(order="F")
    return scene.add_volume(
        image,
        scalars=name,
        cmap=cmap,
        clim=[-db_range, 0.0],
        opacity=list(opacity),
        mapper="smart",
        show_scalar_bar=show_scalar_bar,
        scalar_bar_args=colorbar_args(name),
    )


_FULL_OPACITY: dict[int, list[tuple[float, float]]] = {}  # each volume as first drawn


def fade_volume(volume, fraction: float) -> None:
    """Make a volume fainter or bring it back: 0 hides it, 1 shows it as first drawn.

    Parameters
    ----------
    volume : pyvista.Actor
        A volume from `add_db_volume` (or ``scene.add_volume``).
    fraction : float
        How much of the volume to show, from 0 to 1. For a smooth fade-in over ``n``
        movie frames, use ``ease(k / (n - 1))`` at frame ``k``.

    Notes
    -----
    The change appears at the next drawing of the scene: ``scene.write_frame()`` does
    that in a movie; for a second screenshot call ``scene.render()`` first.
    """
    curve = volume.prop.GetScalarOpacity()  # opacity as a function of the value
    if id(volume) not in _FULL_OPACITY:
        nodes = []
        for i in range(curve.GetSize()):
            node = [0.0] * 4  # value, opacity, midpoint, sharpness
            curve.GetNodeValue(i, node)
            nodes.append((node[0], node[1]))
        _FULL_OPACITY[id(volume)] = nodes
    curve.RemoveAllPoints()
    for value, opacity in _FULL_OPACITY[id(volume)]:
        curve.AddPoint(value, opacity * fraction)
