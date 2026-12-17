"""Row-column (RCA) probes: one matrix of crossings, wired by columns and by rows."""

import numpy as np
import pytest

from esdiva.emission import Emission
from esdiva.transducers import (
    MatrixArrayTransducer,
    RadialProfileTransducer,
    RowColumnAddressedTransducer,
)

C = 1540.0


def test_rows_steer_along_their_own_axis():
    """The rows are the columns turned 90° about z: a steered plane wave must give
    them the same delay ramp (along y) as the columns get along x. Steering once
    used the global x axis, so the rows' delays were all zero."""
    rca = RowColumnAddressedTransducer(
        n_elements=16, element_width_mm=0.2, kerf_mm=0.05
    )
    cols = rca.columns.compute_delays(angle_steering_deg=10.0, c=C)
    rows = rca.rows.compute_delays(angle_steering_deg=10.0, c=C)
    pitch_m = rca.pitch_mm * 1e-3
    expected = np.arange(16) * pitch_m * np.sin(np.deg2rad(10.0)) / C
    np.testing.assert_allclose(cols, expected, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(np.sort(rows), expected, rtol=1e-9, atol=1e-15)


def _cap():
    """A diverging dome of 1 mm curvature radius on a 0.3 mm crossing."""
    return RadialProfileTransducer(
        diameter_mm=0.3,
        surface_sag_mm=lambda r: np.sqrt(1.0 - r**2) - 1.0,
        no_sub_diameter=6,
        frequency_Hz=5e6,
    )


def _centres(probe):
    return np.sort(np.round([q.mean(0) for q in probe.sub_quad_verts], 9), axis=0)


def test_columns_and_rows_wire_the_same_crossings():
    """An RCA is one matrix: both electrode sets hold exactly its crossings (lens
    caps included), grouped by column for one and by row for the other."""
    rca = RowColumnAddressedTransducer(
        n_elements=4, element_width_mm=0.3, kerf_mm=0.05, element=_cap()
    )
    np.testing.assert_array_equal(_centres(rca.columns), _centres(rca.matrix))
    np.testing.assert_array_equal(_centres(rca.rows), _centres(rca.matrix))
    col0 = np.array(rca.columns.sub_quad_verts)[np.asarray(rca.columns.sub_el_idx) == 0]
    row0 = np.array(rca.rows.sub_quad_verts)[np.asarray(rca.rows.sub_el_idx) == 0]
    assert np.ptp(col0[..., 0]) < 0.31e-3 < np.ptp(col0[..., 1])  # Along y.
    assert np.ptp(row0[..., 1]) < 0.31e-3 < np.ptp(row0[..., 0])  # Along x.
    # Every bar's wave starts from its caps' phase centres, behind the face.
    cap = rca.matrix.element
    z_c = cap.element_lens_centers[0, 2]
    assert z_c < 0
    np.testing.assert_allclose(rca.columns.element_lens_centers[:, 2], z_c)
    np.testing.assert_allclose(rca.rows.element_lens_delays, cap.element_lens_delays[0])


def test_matrix_copies_its_element_onto_every_cell():
    cap = _cap()
    one = MatrixArrayTransducer(
        n_elements_x=1, n_elements_y=1, element_width_mm=0.3, element_height_mm=0.3,
        kerf_x_mm=0.0, kerf_y_mm=0.0, element=cap, frequency_Hz=5e6,
    )  # fmt: skip
    points = np.array([[0.0, 0.0, 2.0], [1.0, 0.5, 3.0]])
    field = Emission(one, monochromatic=True, verbose=False)(points)[0]
    np.testing.assert_allclose(
        field, Emission(cap, monochromatic=True, verbose=False)(points)[0], rtol=1e-6
    )
    grid = MatrixArrayTransducer(
        n_elements_x=3, n_elements_y=2, element_width_mm=0.3, element_height_mm=0.3,
        kerf_x_mm=0.1, kerf_y_mm=0.1, element=cap,
    )  # fmt: skip
    grid.transform(np.array([[1, 0, 0, 5.0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]))
    expected = grid.element_centers + [0.0, 0.0, cap.element_lens_centers[0, 2]]
    np.testing.assert_allclose(grid.element_lens_centers, expected, atol=1e-12)
    np.testing.assert_allclose(grid.element_lens_delays, cap.element_lens_delays[0])
    with pytest.raises(ValueError, match="neighbours would overlap"):
        MatrixArrayTransducer(
            n_elements_x=2, n_elements_y=2, element_width_mm=0.2,
            element_height_mm=0.2, kerf_x_mm=0.0, kerf_y_mm=0.0, element=cap,
        )  # fmt: skip
