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


def test_db_volume_renders_and_fades():
    axis = np.linspace(-1, 1, 21)
    r2 = axis[:, None, None] ** 2 + axis[None, :, None] ** 2 + axis[None, None, :] ** 2
    field = Field(np.exp(-4 * r2), {"x": axis, "y": axis, "z": axis + 10})
    scene = dark_scene(window_size=(200, 200), off_screen=True)
    volume = add_db_volume(scene, field, db_range=20, opacity=(0.0, 0.5, 1.0))
    look_at(scene, (0, 0, 10), 8, azimuth_deg=0)
    lit = scene.screenshot(return_img=True).astype(float).mean()
    fade_volume(volume, 0.0)
    scene.render()
    dark = scene.screenshot(return_img=True).astype(float).mean()
    scene.close()
    assert lit > dark + 1  # the volume is drawn, and fading removes it
    with pytest.raises(ValueError):
        add_db_volume(pv.Plotter(off_screen=True), field, quantity="energy")


def test_db_volume_refuses_a_moved_field():
    axis = np.linspace(-1, 1, 5)
    field = Field(np.ones((5, 5, 5)), {"x": axis, "y": axis, "z": axis})
    shifted = np.eye(4)
    shifted[0, 3] = 2.0
    with pytest.raises(ValueError, match="resample"):
        add_db_volume(pv.Plotter(off_screen=True), field.transform(shifted))
