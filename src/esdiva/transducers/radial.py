"""Single-element transducer with an arbitrary radial surface profile ``z(r)``."""

from typing import Callable, Dict, List, Tuple

import numpy as np

from esdiva.utilities.surface_subdivision import subdivide_cartesian, subdivide_radial

from . import validators
from .base import TransducerBase


class RadialProfileTransducer(TransducerBase):
    """Rigid single element whose surface is any radial sag ``z(r)``.

    Covers every axisymmetric cap — flat piston, convex dome, concave bowl,
    aspheric lens. The highest point of the profile is pinned to ``z = 0`` and the
    rest recedes to ``z < 0`` (for a concave bowl that apex is the rim, for a
    convex/divergent cap it is the centre); a pure z-translation leaves the
    far-field directivity unchanged.

    Parameters
    ----------
    diameter_mm : float
        Aperture diameter in millimetres.
    surface_sag_mm : callable
        ``r_mm (ndarray) -> z_mm (ndarray)`` radial profile, in millimetres
        (same mm convention as ``diameter_mm``). Converted to SI internally.
    frequency_Hz : float, default: 1e6
        Centre frequency in Hz.
    no_sub_diameter : int, default: 40
        Subdivision resolution across the diameter (``n_rings = no_sub_diameter // 2``).
    method : {"radial", "cartesian"}, default: "radial"
        ``"radial"`` tiles by concentric rings — no shear, exact circular rim,
        right for any curved cap. ``"cartesian"`` tiles an ``(x, y)`` grid — fine
        for a flat / mildly curved piston, shears a strongly curved cap.
    ratio_big_patches : float, default: 0.8
        Fraction of outer rings kept coarse (radial method).
    refine_factor : int, default: 3
        Sub-ring count for the refined inner rings (radial method).
    """

    def __init__(
        self,
        *,
        diameter_mm: float,
        surface_sag_mm: Callable[[np.ndarray], np.ndarray],
        frequency_Hz: float = 1e6,
        no_sub_diameter: int = 40,
        method: str = "radial",
        ratio_big_patches: float = 0.8,
        refine_factor: int = 3,
    ) -> None:
        super().__init__()
        validators.validate_positive(diameter_mm, "diameter_mm", strict=True)
        validators.validate_integer(no_sub_diameter, "no_sub_diameter", min_val=4)
        if method not in ("radial", "cartesian"):
            raise ValueError(f"method must be 'radial' or 'cartesian', got {method!r}")

        self.type, self.name = "convex_bowl", "RadialProfileTransducer"
        self.diameter = diameter_mm * 1e-3
        self.radius = self.diameter / 2

        # The user profile is mm->mm (package convention); wrap it into the internal
        # SI callable r_m->z_m the tilers and virtual_source_m expect.
        def _sag_m(r_m, _f=surface_sag_mm):
            return np.asarray(_f(np.asarray(r_m, float) * 1e3), float) * 1e-3

        # Pin the highest point of the profile to z=0; the rest recedes to z<0.
        z_peak = float(np.max(_sag_m(np.linspace(0.0, self.radius, 512))))
        self._sag = lambda r, _s=_sag_m, _z0=z_peak: _s(r) - _z0

        self.no_sub_diameter = self.no_sub_x = self.no_sub_y = no_sub_diameter
        self.method = method
        self.ratio_big_patches = ratio_big_patches
        self.refine_factor = refine_factor
        self.n_elements = 1
        self.elem_width = self.elem_height = self.diameter
        self.fc = float(frequency_Hz)
        self._lens_fit_cache: Tuple[float, float, float] | None = None
        _ = self.sub_quad_verts

    def _compute_element_centers(self) -> np.ndarray:
        return np.array([[0.0, 0.0, 0.0]])

    def _build_subdivisions(self) -> Tuple[List[np.ndarray], float, List[int]]:
        if self.method == "radial":
            frames = subdivide_radial(
                self._sag,
                self.radius,
                self.no_sub_diameter // 2,
                ratio_big_patches=self.ratio_big_patches,
                refine_factor=self.refine_factor,
            )
        else:
            r = self.radius

            def fn(x, y):
                return np.array([x, y, float(self._sag(np.array([np.hypot(x, y)]))[0])])

            frames = subdivide_cartesian(
                fn,
                u_range=(-r, r),
                v_range=(-r, r),
                n_u=self.no_sub_diameter,
                n_v=self.no_sub_diameter,
                inside_fn=lambda x, y: x * x + y * y
                <= (self.ratio_big_patches * r) ** 2,
                accept_fn=lambda x, y: x * x + y * y <= (1.005 * r) ** 2,
                border_refine=self.refine_factor,
                normalize_patch_size=True,
            )
        self._sub_patch_frames = frames
        return (
            frames["corners"],
            float(np.mean(frames["wu"] * frames["wv"])),
            frames["el_idx"],
        )

    def _build_patch_frames(self) -> Dict:
        _ = self.sub_quad_verts
        assert self._sub_patch_frames is not None
        return self._sub_patch_frames

    @property
    def virtual_source_m(self) -> np.ndarray:
        """Geometric centre of curvature of the cap, from its shape alone.

        **No field is simulated.** A rigid cap moves as one surface, so by Huygens every
        point emits in phase at ``t = 0`` and the initial wavefront *is* the surface; a
        spherical surface radiates from its centre of curvature. Diverging cap → behind
        (``z < 0``); converging bowl → in front (``z > 0``, the focus).

        Found by least-squares fitting the stored ``z(r)`` to an on-axis circle: expanding
        ``r² + (z − z_c)² = R_c²`` to ``r² + z² = 2·z_c·z + const`` is linear in ``z_c``,
        so one line fit recovers the centre (exact for a sphere). For a cap that is not a
        sphere (an aspheric, a dimpled lens) the circle can miss where the wave really
        comes from: beamformers use the field-based `element_lens_centers` instead.
        On-axis by symmetry (``x = y = 0``); a flat piston collapses to ``(0, 0, 0)``.

        Returns
        -------
        (3,) numpy.ndarray
            Centre of curvature ``[0, 0, z_c]`` in metres, in the cap's rest frame:
            negative behind the aperture (diverging cap), positive in front
            (converging bowl), zero for a flat piston.
        """
        r = np.linspace(0.0, self.radius, 256)
        z = np.asarray(self._sag(r), dtype=float)
        if float(np.ptp(z)) < 1e-12 * self.radius:  # flat piston: no curvature
            return np.array([0.0, 0.0, 0.0])
        # Geometric centre; that it is the acoustically right datum is confirmed by
        # sweeping it in a pulse-echo PSF (the lobe tightens vs the aperture plane).
        # r²+z² = 2·z_c·z + const: slope against z (col 0) is 2·z_c.
        coeff, *_ = np.linalg.lstsq(
            np.column_stack([z, np.ones_like(z)]), r * r + z * z, rcond=None
        )
        return np.array([0.0, 0.0, float(coeff[0]) / 2.0])

    @property
    def element_lens_centers(self) -> np.ndarray:
        """Phase centre of the cap: where its wave appears to start, ``(1, 3)`` in m.

        A curved cap's wave is not a simple spherical wave from one point. Far away it
        is, almost: its phase across the main lobe looks like a wave from one point on
        the axis, the *phase centre* (an antenna-theory notion). eSDIva finds it from
        the cap's own field, not its shape: `Emission` gives the complex pressure at
        `fc` on an arc 30 Fresnel lengths ``D²/λ`` away (the far field, where the
        apparent centre stops moving with range), and a fit of that phase across the
        main lobe (down to −20 dB, weighted by power) gives the point. It needs no
        initial guess: far away the phase is ``φ₀ + k·z_c·cos θ``, a straight-line fit
        in ``cos θ``, then refined with exact distances. For a sphere it sits close to
        the centre of curvature (`virtual_source_m`); for an aspheric or dimpled cap
        it can be far from it, and the field is what a beamformer needs. Computed
        once (about 0.1 s, c = 1540 m/s) and kept with the transducer and its copies.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(1, 3)``; follows `transform` and `aim`.
        """
        z_c = self._lens_fit()[0]
        return self.element_centers + z_c * self.element_normals

    @property
    def element_lens_delays(self) -> np.ndarray:
        """Time the cap's wave passes its phase centre, ``(1,)`` in s.

        The on-axis arrival (group delay, the time the pulse's envelope arrives,
        measured as the slope of the phase with frequency around `fc`) minus the
        travel time from `element_lens_centers`. Negative for a diverging cap (the
        wave seems to have left the point behind the face before t = 0), positive for
        a converging one (it reaches its focus after t = 0), zero for a flat piston.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(1,)``.
        """
        return np.array([self._lens_fit()[1]])

    def _lens_fit(self) -> Tuple[float, float]:
        """Phase centre (m along the axis from the face) and its delay (s), cached.

        A flat piston is exact without a field: its centre, at t = 0.
        """
        if self._lens_fit_cache is not None and self._lens_fit_cache[0] == self.fc:
            return self._lens_fit_cache[1], self._lens_fit_cache[2]
        if float(np.ptp(self._sag(np.linspace(0.0, self.radius, 256)))) < 1e-12:
            self._lens_fit_cache = (self.fc, 0.0, 0.0)
            return 0.0, 0.0
        from esdiva.emission import Emission  # Late: emission imports transducers.

        c, rest = 1540.0, self.copy()  # The copy's fc is varied below.
        k = 2 * np.pi * self.fc / c
        r_arc = max(30 * self.diameter**2 * self.fc / c, 40 * c / self.fc)
        theta = np.radians(np.linspace(0.0, 80.0, 401))
        # The fit runs in the cap's own frame (axis +z, face at z = 0); the field is
        # sampled where those points are now, after any `transform` or `aim`.
        arc = r_arc * np.stack([np.sin(theta), 0 * theta, np.cos(theta)], axis=1)
        R, t = (
            getattr(self, "_pose_R", np.eye(3)),
            getattr(self, "_pose_t", np.zeros(3)),
        )
        sim = Emission(
            rest, c=c, monochromatic=True, complex_output=True, verbose=False
        )
        p = sim((arc @ R.T + t) * 1e3)[0].astype(np.complex128)
        # Main lobe: from the axis out to where the field first drops 20 dB.
        lobe = np.cumprod(np.abs(p) >= 0.1 * np.abs(p[0])).astype(bool)
        w, phase, pts = np.abs(p[lobe]) ** 2, np.unwrap(np.angle(p[lobe])), arc[lobe]
        # Far away, a wave from (0, 0, z_c) has phase φ₀ + k·z_c·cos θ: a line fit.
        A = np.stack([np.ones(lobe.sum()), k * np.cos(theta[lobe])], axis=1)
        z_c = np.linalg.lstsq(A * np.sqrt(w)[:, None], phase * np.sqrt(w), rcond=None)
        z_c = float(z_c[0][1])
        for _ in range(5):  # Refine with exact distances (Gauss-Newton on z_c).
            dist = np.linalg.norm(pts - [0.0, 0.0, z_c], axis=1)
            resid = phase + k * dist
            slope = k * (pts[:, 2] - z_c) / dist  # d(phase model)/d(z_c)
            resid -= np.average(resid, weights=w)
            slope -= np.average(slope, weights=w)
            z_c += float(np.sum(w * slope * resid) / np.sum(w * slope**2))
        # Group delay on the axis: the phase slope with frequency, fc ± 1 %.
        axis_pt = (np.array([[0.0, 0.0, r_arc]]) @ R.T + t) * 1e3
        step, unwound = 0.01, []
        for f in (self.fc * (1 - step), self.fc * (1 + step)):
            rest.fc = f
            sim.set("transducer", rest)
            p_ax = sim(axis_pt)[0][0]
            unwound.append(np.angle(p_ax * np.exp(2j * np.pi * f * r_arc / c)))
        d_phase = np.angle(np.exp(1j * (unwound[1] - unwound[0])))
        t_group = r_arc / c - d_phase / (2 * np.pi * self.fc * 2 * step)
        delay = t_group - (r_arc - z_c) / c
        self._lens_fit_cache = (self.fc, z_c, delay)
        return z_c, delay

    def __repr__(self) -> str:
        return (
            f"RadialProfileTransducer(diameter={self.diameter * 1e3:.2f} mm, "
            f"method={self.method}, no_sub_diameter={self.no_sub_diameter}, "
            f"fc={self.fc / 1e6:.2f} MHz, patches={self.n_sub_patches})"
        )
