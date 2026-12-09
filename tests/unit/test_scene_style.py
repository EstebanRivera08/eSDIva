"""The dark scene style: camera convention, easing, and a dB volume that renders."""

import numpy as np
import pytest
import pyvista as pv

from esdiva import Field
from esdiva.plotting import add_db_volume, dark_scene, ease, fade_volume, look_at


def test_look_at_keeps_depth_down_and_distance():
    scene = dark_scene(off_screen=True)
    look_at(scene, (0, 0, 20), 100, azimuth_deg=-55)
    position = np.array(scene.camera.position)
    assert np.isclose(np.linalg.norm(position - [0, 0, 20]), 100)
    assert position[2] < 20  # camera above the field (smaller depth): looking down
    assert scene.camera.up == (0, 0, -1)
    scene.close()


def test_ease_rests_at_both_ends():
    assert ease(-1) == 0 and ease(0) == 0 and ease(0.5) == 0.5 and ease(2) == 1


def _opacity_curve(volume):
    """(value, opacity) nodes of a volume's opacity curve."""
    curve = volume.prop.GetScalarOpacity()
    nodes = []
    for i in range(curve.GetSize()):
        node = [0.0] * 4
        curve.GetNodeValue(i, node)
        nodes.append((node[0], node[1]))
    return np.array(nodes)


def test_db_volume_scale_and_fade():
    # No rendering: headless CI has no OpenGL to draw volumes, so the test reads
    # back what was set, the dB range and the opacity curve.
    axis = np.linspace(-1, 1, 21)
    r2 = axis[:, None, None] ** 2 + axis[None, :, None] ** 2 + axis[None, None, :] ** 2
    field = Field(np.exp(-4 * r2), {"x": axis, "y": axis, "z": axis + 10})
    scene = dark_scene(window_size=(200, 200), off_screen=True)
    volume = add_db_volume(scene, field, db_range=20, opacity=(0.0, 0.5, 1.0))
    drawn = _opacity_curve(volume)
    assert np.allclose(volume.mapper.scalar_range, (-20, 0))
    assert np.isclose(drawn[:, 1].max(), 1.0, atol=0.01)  # peak as solid as asked
    fade_volume(volume, 0.0)
    assert np.allclose(_opacity_curve(volume)[:, 1], 0.0)  # hidden
    fade_volume(volume, 1.0)
    assert np.allclose(_opacity_curve(volume), drawn)  # back exactly as drawn
    scene.close()
    with pytest.raises(ValueError):
        add_db_volume(pv.Plotter(off_screen=True), field, quantity="energy")


def test_db_volume_refuses_a_moved_field():
    axis = np.linspace(-1, 1, 5)
    field = Field(np.ones((5, 5, 5)), {"x": axis, "y": axis, "z": axis})
    shifted = np.eye(4)
    shifted[0, 3] = 2.0
    with pytest.raises(ValueError, match="resample"):
        add_db_volume(pv.Plotter(off_screen=True), field.transform(shifted))
