"""Tests for esdiva.transducers.linear.LinearArrayTransducer."""

import numpy as np
import pytest

from esdiva.transducers import LinearArrayTransducer


class TestLinearCreation:
    def test_stored_dimensions_si(self, linear_4elem):
        """Dimensions are stored in SI units (metres)."""
        assert linear_4elem.elem_width == pytest.approx(0.25e-3)
        assert linear_4elem.elem_height == pytest.approx(5.0e-3)
        assert linear_4elem.kerf == pytest.approx(0.05e-3)

    def test_pitch(self, linear_4elem):
        expected_pitch = (0.25 + 0.05) * 1e-3
        assert linear_4elem.pitch == pytest.approx(expected_pitch)

    def test_default_frequency_warning(self, capsys):
        """When no frequency_Hz is given, a warning is printed."""
        LinearArrayTransducer(
            n_elements=2,
            element_width_mm=0.25,
            element_height_mm=5.0,
            kerf_mm=0.05,
            no_sub_x=1,
            no_sub_y=1,
        )
        captured = capsys.readouterr()
        assert "1 MHz" in captured.out


class TestLinearElementCenters:
    def test_count(self, linear_4elem):
        centers = linear_4elem.element_centers
        assert centers.shape == (4, 3)

    def test_symmetric(self, linear_8elem):
        """Element centers should be symmetric around x=0."""
        centers = linear_8elem.element_centers
        x_coords = centers[:, 0]
        assert abs(x_coords.sum()) < 1e-12

    def test_z_at_zero(self, linear_4elem):
        """All element centers sit on the z=0 plane."""
        centers = linear_4elem.element_centers
        np.testing.assert_allclose(centers[:, 2], 0.0)

    def test_y_at_zero(self, linear_4elem):
        """All element centers sit on the y=0 plane."""
        centers = linear_4elem.element_centers
        np.testing.assert_allclose(centers[:, 1], 0.0)


class TestLinearSubdivisions:
    def test_count(self, linear_4elem):
        """Total patches = n_elements * no_sub_x * no_sub_y."""
        expected = 4 * 1 * 2  # 8 patches
        assert len(linear_4elem.sub_quad_verts) == expected
        assert len(linear_4elem.sub_el_idx) == expected

    def test_quad_shape(self, linear_4elem):
        """Each subdivision quad has 4 vertices of 3 coordinates."""
        for quad in linear_4elem.sub_quad_verts:
            assert quad.shape == (4, 3)

    def test_n_sub_patches_property(self, linear_4elem):
        assert linear_4elem.n_sub_patches == 4 * 1 * 2


class TestLinearElevationLens:
    """Elevation-lens datum and sag (the Field II `xdc_focused_array` convention).

    The cylindrical lens references the element face (rim, y = ±height/2) at z = 0 and
    dishes the surface back, so the centre (y = 0) is the deepest point at −sag, where
    ``sag = R − √(R² − (height/2)²)``. This matches Field II, which keeps the flat
    element face at z = 0; reception adds ``sag/c`` per aperture as the lens group delay.
    """

    @staticmethod
    def _lensed(elev_mm=8.0, h_mm=1.5, R_check=None):
        return LinearArrayTransducer(
            n_elements=4,
            element_width_mm=0.25,
            element_height_mm=h_mm,
            kerf_mm=0.05,
            no_sub_x=1,
            no_sub_y=10,
            elevation_focus_mm=elev_mm,
            frequency_Hz=5e6,
        )

    def test_sag_zero_when_flat(self, linear_4elem):
        """A flat aperture (no lens) has zero elevation sag."""
        assert linear_4elem.elevation_lens_sag == 0.0

    def test_sag_formula(self):
        """Sag equals R − √(R² − (height/2)²) in metres."""
        tx = self._lensed(elev_mm=8.0, h_mm=1.5)
        R, h = 8e-3, 1.5e-3
        assert tx.elevation_lens_sag == pytest.approx(R - np.sqrt(R**2 - (h / 2) ** 2))

    def test_rim_at_zero_centre_recessed(self):
        """Rim patches sit at z≈0; the centre is recessed to ≈ −sag (rim-referenced)."""
        tx = self._lensed(elev_mm=8.0, h_mm=1.5)
        z = np.stack(tx.sub_quad_verts)[:, :, 2]
        assert z.max() == pytest.approx(0.0, abs=1e-9)
        assert z.min() == pytest.approx(-tx.elevation_lens_sag, abs=1e-9)


class TestLinearDelays:
    def test_shape(self, linear_4elem):
        delays = linear_4elem.compute_delays(focus_mm=[0, 0, 20])
        assert delays.shape == (4,)

    def test_minimum_is_zero(self, linear_4elem):
        delays = linear_4elem.compute_delays(focus_mm=[0, 0, 20])
        assert delays.min() == pytest.approx(0.0)

    def test_non_negative(self, linear_4elem):
        delays = linear_4elem.compute_delays(focus_mm=[0, 0, 20])
        assert np.all(delays >= 0)

    def test_symmetric_focus_symmetric_delays(self, linear_8elem):
        """On-axis focus should yield symmetric delays."""
        delays = linear_8elem.compute_delays(focus_mm=[0, 0, 30])
        np.testing.assert_allclose(delays, delays[::-1], atol=1e-12)


class TestLinearApodization:
    def test_shape(self, linear_4elem):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            apod = linear_4elem.compute_apodization(focus_mm=[0, 0, 20], FoverD=1.0)
        assert apod.shape == (4,)

    def test_non_negative(self, linear_4elem):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            apod = linear_4elem.compute_apodization(focus_mm=[0, 0, 20], FoverD=1.0)
        assert np.all(apod >= 0)

    def test_none_type_defaults_rect(self, linear_4elem):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            linear_4elem.compute_apodization(
                focus_mm=[0, 0, 20], FoverD=1.0, apodization_type=None
            )
        assert linear_4elem.apodization_type == "rect"


class TestConvexApodization:
    """F/D on a convex array keeps its flat-array meaning: aperture width r/(F/D)
    along the arc, centred on the elements facing the focus. The flat window it
    replaced put a 10° focus's aperture around 20°."""

    R_MM = 40.0

    def _probe(self):
        from esdiva.transducers import ConvexArrayTransducer

        return ConvexArrayTransducer(
            n_elements=96, element_width_mm=0.4, element_height_mm=8, kerf_mm=0.05,
            radius_of_curvature_mm=self.R_MM, no_sub_x=1, no_sub_y=1, frequency_Hz=3.5e6,
        )  # fmt: skip

    @pytest.mark.parametrize("angle_deg", [0.0, 10.0, -15.0])
    def test_aperture_centred_on_focus_with_width_r_over_f(self, angle_deg):
        probe, r_mm, f_over_d = self._probe(), 40.0, 2.0
        a = np.deg2rad(angle_deg)
        focus = [
            (self.R_MM + r_mm) * np.sin(a),
            0,
            (self.R_MM + r_mm) * np.cos(a) - self.R_MM,
        ]
        w = probe.compute_apodization(focus_mm=focus, FoverD=f_over_d, inplace=False)
        e = probe.element_centers * 1e3
        element_angle = np.arctan2(e[:, 0], e[:, 2] + self.R_MM)
        on = element_angle[w > 0]
        np.testing.assert_allclose(on.mean(), a, atol=np.deg2rad(0.4))
        arc_width = self.R_MM * (on.max() - on.min()) + probe.pitch * 1e3
        assert arc_width == pytest.approx(r_mm / f_over_d, abs=probe.pitch * 1e3)


def _pose(angle_deg=25.0, shift_mm=(8.0, -3.0, -30.0)):
    """4x4 pose: tilt about y, then a shift that puts the array below z = 0."""
    a = np.deg2rad(angle_deg)
    T = np.eye(4)
    T[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    T[:3, 3] = shift_mm
    return T


@pytest.mark.parametrize("kind", ["linear", "matrix"])
def test_focus_read_in_the_array_frame(kind):
    """A moved array focusing on the moved point fires and weights its elements as
    at rest. Before the fix, "in front of" used world z (the moved focus has z < 0,
    so it fired a diverging wave) and the aperture window used world x."""
    from esdiva.transducers import MatrixArrayTransducer

    if kind == "linear":
        make = lambda: LinearArrayTransducer(  # noqa: E731
            n_elements=48, element_width_mm=0.25, element_height_mm=4, kerf_mm=0.05,
            no_sub_x=1, no_sub_y=1, frequency_Hz=5e6,
        )  # fmt: skip
    else:
        make = lambda: MatrixArrayTransducer(  # noqa: E731
            n_elements_x=16, n_elements_y=16, element_width_mm=0.3,
            element_height_mm=0.3, kerf_x_mm=0.05, kerf_y_mm=0.05,
            no_sub_x=1, no_sub_y=1, frequency_Hz=5e6,
        )  # fmt: skip
    focus_local = np.array([2.0, 0.0, 20.0])
    rest, moved = make(), make()
    T = _pose()
    moved.transform(T)
    focus_world = T[:3, :3] @ focus_local + T[:3, 3]
    assert focus_world[2] < 0  # The case world-z logic got wrong.
    for probe, focus in ((rest, focus_local), (moved, focus_world)):
        probe.compute_delays(focus_mm=focus)
        probe.compute_apodization(
            focus_mm=focus, FoverD=1.5, apodization_type="hanning"
        )
    np.testing.assert_allclose(moved.delays, rest.delays, atol=1e-12)
    np.testing.assert_allclose(moved.apodization, rest.apodization, atol=1e-12)
    np.testing.assert_allclose(
        moved.to_local(focus_world * 1e-3), focus_local * 1e-3, atol=1e-12
    )


def test_patch_apodization_weights_each_patch():
    """Each patch radiates with apodization[element] x patch_apodization[patch]; the
    three ways to set it (flat, per element, function of position) agree."""
    from esdiva import Emission

    arr = LinearArrayTransducer(
        n_elements=4, element_width_mm=0.3, element_height_mm=4.0, kerf_mm=0.05,
        no_sub_x=1, no_sub_y=4, frequency_Hz=3e6,
    )  # fmt: skip
    pts = np.array([[0.0, 1.0, 20.0], [0.0, -1.0, 20.0], [1.0, 0.0, 15.0]])

    def field():
        return Emission(arr, monochromatic=True, verbose=False)(pts)[0]

    ref = field()
    arr.patch_apodization = np.full(arr.n_sub_patches, 0.5)
    np.testing.assert_allclose(field(), 0.5 * ref, rtol=1e-5)
    arr.patch_apodization = lambda x_mm, y_mm: np.cos(np.pi * y_mm / 4.0)
    tapered = field()
    flat = arr.patch_apodization
    idx = np.asarray(arr.sub_el_idx)
    arr.patch_apodization = np.stack([flat[idx == e] for e in range(arr.n_elements)])
    np.testing.assert_allclose(field(), tapered, rtol=1e-5)
    assert not np.allclose(tapered, ref * tapered[2] / ref[2])  # the taper matters
    # Only the +y half of each face drives: the field leans to +y.
    arr.patch_apodization = lambda x_mm, y_mm: (y_mm > 0).astype(float)
    upper, lower, _ = field()
    assert upper > 1.05 * lower
    arr.patch_apodization = None
    np.testing.assert_allclose(field(), ref, rtol=1e-6)
    with pytest.raises(ValueError, match="patch_apodization"):
        arr.patch_apodization = np.ones((4, 3))
