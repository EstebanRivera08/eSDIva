"""Field: canvas -> resample -> combine must preserve values and act point by point."""

import numpy as np
import pytest
from esdiva import Field

AXIS = np.linspace(-2, 2, 9)
GRID = {
    "x_extent": [-3, 5],
    "y_extent": [-2, 2],
    "z_extent": [-2, 2],
    "dx": 0.5,
    "dy": 0.5,
    "dz": 0.5,
}


@pytest.fixture
def box():
    return Field(np.ones((9, 9, 9)), {"x": AXIS, "y": AXIS, "z": AXIS})


def shift_x(mm):
    T = np.eye(4)
    T[0, 3] = mm
    return T


def test_canvas_sum_counts_overlap(box):
    canvas = Field.canvas(GRID)
    total = sum(f.resample(canvas) for f in (box, box.transform(shift_x(2.0))))
    # Grid-aligned shift: two boxes of 729 ones, overlapping where both reach.
    assert total.data.sum() == pytest.approx(2 * 729)
    assert total.data.max() == pytest.approx(2.0)


def test_rotation_round_trip_and_bounded_resample(box):
    """A rotation then its inverse puts every point back; a rotated box resampled
    trilinearly stays within its values (0..1)."""
    a = np.deg2rad(37.0)
    rot = np.eye(4)
    rot[[0, 0, 2, 2], [0, 2, 0, 2]] = [np.cos(a), np.sin(a), -np.sin(a), np.cos(a)]
    back = box.transform(np.linalg.inv(rot) @ rot).to_mesh().points
    assert np.allclose(back, box.to_mesh().points)
    assert not np.allclose(box.transform(rot).to_mesh().points, box.to_mesh().points)
    rotated = box.transform(rot).resample(Field.canvas(GRID)).data
    assert (
        np.isfinite(rotated).all()
        and 0.0 <= rotated.min() <= rotated.max() <= 1.0 + 1e-9
    )


def test_pointwise_ops(box):
    assert np.allclose((box - box).data, 0.0)
    assert np.allclose((2 * box * box / 4).data, 0.5)


def test_numpy_interop_keeps_grid(box):
    shifted = box * -4.0
    root = np.sqrt(np.abs(shifted))  # ufuncs stay Fields on the same grid
    assert isinstance(root, Field) and root.coords is box.coords
    assert np.allclose(np.asarray(root), 2.0)
    assert np.allclose(np.maximum(box, shifted).data, 1.0)
    assert box.shape == (9, 9, 9) and box.ndim == 3


def test_time_reductions():
    t = np.arange(4.0)[:, None, None, None]
    f = Field(t * np.ones((4, 9, 9, 9)), {"x": AXIS, "y": AXIS, "z": AXIS})
    rms = np.sqrt((f**2).mean(axis=0))  # RMS over time of 0, 1, 2, 3
    assert isinstance(rms, Field) and rms.shape == (9, 9, 9)
    assert np.allclose(rms.data, np.sqrt(14 / 4))
    assert np.allclose(np.max(f, axis=0).data, 3.0)
    assert f.max() == 3.0
    with pytest.raises(ValueError, match="over time only"):
        f.mean(axis=1)


def test_beamformer_axes_accepted():
    f = Field(np.zeros((9, 9, 9)), {"x_mm": AXIS, "y_mm": AXIS, "z_mm": AXIS})
    assert np.array_equal(f.coords["x"], AXIS)


def test_missing_axis_raises():
    with pytest.raises(ValueError, match="missing 'z'"):
        Field(np.zeros((9, 9, 9)), {"x": AXIS, "y": AXIS})


def test_show_returns_plotter_and_plot_is_deprecated(monkeypatch):
    import pyvista as pv

    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    ramp = Field(np.arange(9.0**3).reshape(9, 9, 9), {"x": AXIS, "y": AXIS, "z": AXIS})
    plotter = ramp.show(return_plotter=True)
    assert isinstance(plotter, pv.Plotter)
    plotter.close()
    with pytest.warns(DeprecationWarning, match="show"):
        old = ramp.plot(show=False)
    assert isinstance(old, pv.Plotter)
    old.close()
