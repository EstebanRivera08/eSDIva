"""Plane-wave steering of the two arrays of a row-column (RCA) probe."""

import numpy as np

from esdiva.transducers import RowColumnAddressedTransducer

C = 1540.0


def test_rows_steer_along_their_own_axis():
    """The rows are the columns turned 90° about z: a steered plane wave must give
    them the same delay ramp (along y) as the columns get along x. Steering once
    used the global x axis, so the rows' delays were all zero."""
    rca = RowColumnAddressedTransducer(
        n_elements=16, element_width_mm=0.2, kerf_mm=0.05, no_sub_x=1, no_sub_y=2
    )
    cols = rca.columns.compute_delays(angle_steering_deg=10.0, c=C)
    rows = rca.rows.compute_delays(angle_steering_deg=10.0, c=C)
    pitch_m = rca.pitch_mm * 1e-3
    expected = np.arange(16) * pitch_m * np.sin(np.deg2rad(10.0)) / C
    np.testing.assert_allclose(cols, expected, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(np.sort(rows), expected, rtol=1e-9, atol=1e-15)
