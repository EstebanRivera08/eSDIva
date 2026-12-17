"""Mono-element circular transducer types.

All four classes model single-element transducers (no electronic steering).
The aperture is always used at full amplitude --- ``compute_apodization`` is
inherited from ``TransducerBase`` and returns ``[1.0]``.  Use them directly
for a single-focus experiment, or assemble multiple instances into a
``CustomTransducer`` to build multi-element arrays such as a TUS helmet.

Notes
-----
Available classes:

- ``FlatCircularTransducer`` -- Flat piston, simplest unfocused circular source.
- ``ConcaveCircularTransducer`` -- Spherically curved (bowl-shaped) surface.
  Achieves geometric focus without electronic delays.
- ``ConvexCircularTransducer`` -- Spherically convex (dome-shaped) surface.
  The virtual focus is behind the transducer.
- ``FocusedCircularTransducer`` -- Circular-disk aperture curved in one axis
  only (cylindrical arc), producing a line focus.
"""

from time import time as TIME
from typing import Dict, List, Tuple

import numpy as np

from esdiva.utilities.surface_subdivision import subdivide_cartesian, subdivide_radial

from . import validators
from .base import TransducerBase

# ---------------------------------------------------------------------------
# Helper: circular mask for patch tiling
# ---------------------------------------------------------------------------


def _tile_disk(
    radius_m: float,
    no_sub_diameter: int = 25,
    refine_factor: int = 3,
    ratio_big_patches: float = 0.85,
) -> Tuple[List[np.ndarray], float, List[int]]:
    """
    Tile a flat disk with adaptive rectangular patches.

    The bounding box ``[-radius, +radius]²`` is divided into a base grid of
    ``no_sub_diameter × no_sub_diameter`` coarse patches.  Each patch is
    classified by its four corner distances from the origin:

    * **Interior** — all four corners inside the coarse region: kept at coarse
      size ``dx = 2·radius / no_sub_diameter``.
    * **Exterior** — all four corners outside the coarse region: discarded or
      refined.
    * **Boundary** — any corner straddles the edge: subdivided into
      ``refine_factor × refine_factor`` fine patches; only fine patches whose
      centre is inside ``1.005 × radius`` are kept.

    Parameters
    ----------
    radius_m : float
        Disc radius in metres.
    no_sub_diameter : int, default: 25
        Patches across the diameter. Each patch must stay in its
        own far field: side ≪ √(4·l·λ) at the range l of interest.
    refine_factor : int
        Subdivision factor applied to boundary patches.  Default ``3``.
    ratio_big_patches : float
        Fraction of the radius filled with coarse patches (0–1).  The outer
        ``1 - ratio_big_patches`` fraction is refined.  Default ``0.85``.

    Returns
    -------
    quads : list of ndarray (4, 3)
        Patch corner vertices in metres (z = 0 for all).
    mean_area : float
        Mean patch area across all patches in m² (representative scalar).
    el_idx : list of int
        All zeros — every patch belongs to element 0.
    """
    dx = 2.0 * radius_m / no_sub_diameter
    R2 = radius_m**2
    half = no_sub_diameter // 2
    base_coords = (np.arange(no_sub_diameter) - half + 0.5) * dx
    filled_radius = ratio_big_patches

    quads: List[np.ndarray] = []
    total_area = 0.0

    def _add_patch(x0: float, y0: float, size: float) -> None:
        """Append one quad and accumulate its area."""
        x1, y1 = x0 + size, y0 + size
        quads.append(
            np.array(
                [
                    [x0, y0, 0.0],
                    [x1, y0, 0.0],
                    [x1, y1, 0.0],
                    [x0, y1, 0.0],
                ]
            )
        )
        nonlocal total_area
        total_area += size * size

    for cx in base_coords:
        x0c = cx - dx / 2
        for cy in base_coords:
            y0c = cy - dx / 2
            x1c, y1c = x0c + dx, y0c + dx

            # Classify by corners only — no center heuristic
            c_r2 = [
                x0c**2 + y0c**2,
                x1c**2 + y0c**2,
                x1c**2 + y1c**2,
                x0c**2 + y1c**2,
            ]
            all_inside = all(r2 <= filled_radius * R2 for r2 in c_r2)
            all_outside = all(r2 > filled_radius * R2 for r2 in c_r2)

            if all_inside:
                # Interior — keep at coarse resolution
                _add_patch(x0c, y0c, dx)
            elif all_outside:
                # Exterior — entirely outside the disk, skip
                continue
            else:
                # Boundary — straddles the edge, fill with fine patches
                sdx = dx / refine_factor
                for i in range(refine_factor):
                    for j in range(refine_factor):
                        scx = x0c + (i + 0.5) * sdx
                        scy = y0c + (j + 0.5) * sdx
                        if scx**2 + scy**2 <= (1.005 * radius_m) ** 2:
                            _add_patch(x0c + i * sdx, y0c + j * sdx, sdx)

    mean_area = total_area / len(quads) if quads else dx * dx
    el_idx = [0] * len(quads)
    return quads, mean_area, el_idx


def _shift_frames_z(frames: Dict, dz: float) -> None:
    """Translate all patch corners and centers along z by ``dz`` (in place).

    Sets the surface datum — e.g. moves a rim-referenced cap so its apex sits at
    ``z = 0`` (the Field II / datasheet convention).
    """
    for corner in frames["corners"]:
        corner[:, 2] += dz
    frames["centers"][:, 2] += dz


# ---------------------------------------------------------------------------
# FlatCircularTransducer — flat piston
# ---------------------------------------------------------------------------


class FlatCircularTransducer(TransducerBase):
    """
    Flat circular piston transducer (mono-element).

    The aperture is approximated by a square grid of rectangular patches; only
    patches whose centre falls within the circle are included.  Increasing
    ``no_sub_diameter`` improves the circular approximation and the spatial
    accuracy of the SIR simulation.

    Parameters
    ----------
    diameter_mm : float
        Outer diameter of the active aperture in mm.
    no_sub_diameter : int, default: 25
        Patches across the diameter. Each patch must stay in its
        own far field: side ≪ √(4·l·λ) at the range l of interest.
    ratio_big_patches : float
        Fraction of the radius filled with coarse patches (0–1).  The outer
        ``1 - ratio_big_patches`` fraction is refined.  Default ``0.85``.
    refine_factor : int
        Subdivision factor for boundary patches.  Each boundary patch is
        replaced by ``refine_factor²`` smaller patches.  Default ``3``.
    frequency_Hz : float, default: 1e6
        Centre frequency in Hz.

    Notes
    -----
    Because this is a mono-element transducer, ``compute_delays`` returns
    ``[0.0]`` and ``compute_apodization`` returns ``[1.0]``.  All physical
    focusing is achieved through the excitation pulse shape and SIR
    convolution, not electronic delays.
    """

    def __init__(
        self,
        *,
        diameter_mm: float,
        no_sub_diameter: int = 25,
        ratio_big_patches: float = 0.85,
        refine_factor: int = 3,
        frequency_Hz: float = 1e6,
    ) -> None:
        super().__init__()
        t0 = TIME()

        self.type = "circular"
        self.name = "FlatCircularTransducer"

        validators.validate_positive(diameter_mm, "diameter_mm", strict=True)
        validators.validate_integer(no_sub_diameter, "no_sub_diameter", min_val=4)
        validators.validate_integer(refine_factor, "refine_factor", min_val=1)

        self.diameter = diameter_mm * 1e-3
        self.radius = self.diameter / 2
        self.no_sub_diameter = no_sub_diameter
        self.ratio_big_patches = ratio_big_patches
        self.refine_factor = refine_factor
        self.n_elements = 1

        self.elem_width = self.diameter
        self.elem_height = self.diameter
        self.no_sub_x = no_sub_diameter
        self.no_sub_y = no_sub_diameter

        self.fc = float(frequency_Hz)

        _ = self.sub_quad_verts
        print(
            f"FlatCircularTransducer initialised in {TIME() - t0:.4f} s  "
            f"(diameter={diameter_mm:.2f} mm, {self.n_sub_patches} patches, "
            f"coarse={self.diameter / no_sub_diameter * 1e3:.3f} mm, "
            f"border={self.diameter / no_sub_diameter / refine_factor * 1e3:.3f} mm)."
        )

    def _compute_element_centers(self) -> np.ndarray:
        """Single element centred at the origin."""
        return np.array([[0.0, 0.0, 0.0]])

    def _build_subdivisions(
        self,
    ) -> Tuple[List[np.ndarray], float, List[int]]:
        return _tile_disk(
            self.radius,
            self.no_sub_diameter,
            self.refine_factor,
            self.ratio_big_patches,
        )

    def __repr__(self) -> str:
        return (
            f"FlatCircularTransducer("
            f"diameter={self.diameter * 1e3:.2f} mm, "
            f"no_sub_diameter={self.no_sub_diameter}, "
            f"fc={self.fc / 1e6:.2f} MHz, "
            f"patches={self.n_sub_patches})"
        )


# ---------------------------------------------------------------------------
# ConcaveCircularTransducer — spherically curved bowl
# ---------------------------------------------------------------------------


class ConcaveCircularTransducer(TransducerBase):
    """
    Spherically focused single-element transducer (bowl / concave disc).

    The transducer surface is a spherical cap.  All points on the surface are
    equidistant from the geometric focus, so the acoustic wave converges at
    that point without any electronic delays.  Common in HIFU therapy and TUS.

    ``radius_of_curvature_mm`` is the radius of curvature R of the bowl,
    i.e. the value printed on a transducer datasheet (Field II ``xdc_concave``
    ``Rfocus``).  The surface **apex sits at z = 0**, the geometric focus at
    ``z = radius_of_curvature_mm`` in front of the bowl, and the rim is lifted to
    ``z = +sag`` where ``sag = R - sqrt(R² - (D/2)²)``.  ``radius_of_curvature_mm = D/2`` gives
    a hemisphere.

    Parameters
    ----------
    diameter_mm : float
        Outer diameter of the bowl aperture in mm.
    radius_of_curvature_mm : float
        Radius of curvature R in mm (the datasheet focal length).  Must be ``>= D/2``
        (the aperture radius).  ``radius_of_curvature_mm = D/2`` = hemisphere.
    no_sub_diameter : int, default: 25
        Patches across the diameter. Each patch must stay in its
        own far field: side ≪ √(4·l·λ) at the range l of interest.
    method : {'cartesian', 'radial'}
        ``'cartesian'`` (default) uses the arc-length reparameterised Cartesian
        grid via :func:`subdivide_cartesian` — good for shallow bowls.
        ``'radial'`` uses ring-based tiling via :func:`subdivide_radial` —
        preferred at high curvature or for hemispheres (no shear, exact rim).
    ratio_big_patches : float
        Fraction of the surface covered by coarse patches (0–1).  The
        remaining region is refined.  For the radial method, controls inner
        ring refinement; for cartesian, controls border refinement.
        Default ``0.85``.
    refine_factor : int
        Subdivision factor in the refined region.  Default ``3``.
    normalize_patch_size : bool, default: False
        If True, set patch widths to the arc-length step size, ignoring
        Jacobian stretch.  Produces uniform-sized patches.  Useful with
        ``method='cartesian'`` at high curvature to avoid rim-patch inflation.
    frequency_Hz : float, default: 1e6
        Centre frequency in Hz.
    """

    def __init__(
        self,
        *,
        diameter_mm: float,
        radius_of_curvature_mm: float,
        no_sub_diameter: int = 25,
        method: str = "cartesian",
        ratio_big_patches: float = 0.85,
        refine_factor: int = 3,
        normalize_patch_size: bool = False,
        frequency_Hz: float = 1e6,
    ) -> None:
        super().__init__()
        t0 = TIME()

        self.type = "focused_bowl"
        self.name = "ConcaveCircularTransducer"

        validators.validate_positive(diameter_mm, "diameter_mm", strict=True)
        validators.validate_integer(no_sub_diameter, "no_sub_diameter", min_val=4)

        if radius_of_curvature_mm < diameter_mm / 2:
            raise ValueError(
                f"radius_of_curvature_mm ({radius_of_curvature_mm:.2f}) is a radius of "
                f"curvature and must be >= the aperture radius "
                f"({diameter_mm / 2:.2f} mm).  Use radius_of_curvature_mm = D/2 for a hemisphere."
            )
        if method not in ("radial", "cartesian"):
            raise ValueError("method must be 'radial' or 'cartesian'.")

        self.diameter = diameter_mm * 1e-3
        self.radius = self.diameter / 2
        self.no_sub_diameter = no_sub_diameter
        self.method = method
        self.ratio_big_patches = ratio_big_patches
        self.refine_factor = refine_factor
        self.normalize_patch_size = normalize_patch_size
        self.n_elements = 1

        # Radius of curvature = the datasheet focal length (Field II ``Rfocus``).
        # Apex at z=0; geometric focus at z=R in front of the bowl.
        r_ap = self.radius
        R = radius_of_curvature_mm * 1e-3
        self.radius_of_curvature = R
        self._sag = R - np.sqrt(max(R * R - r_ap * r_ap, 0.0))

        # Spherical half-angle from pole to rim
        self._theta_max = np.arcsin(r_ap / R)

        # Ring count from target patch size
        target_size = self.diameter / no_sub_diameter
        dtheta = target_size / R
        self._n_rings = max(3, round(self._theta_max / dtheta))

        self.elem_width = self.diameter
        self.elem_height = self.diameter
        self.no_sub_x = no_sub_diameter
        self.no_sub_y = no_sub_diameter

        self.fc = float(frequency_Hz)

        _ = self.sub_quad_verts
        print(
            f"ConcaveCircularTransducer initialised in {TIME() - t0:.4f} s  "
            f"(diameter={diameter_mm:.2f} mm, "
            f"radius_of_curvature_mm={radius_of_curvature_mm:.2f} mm, "
            f"R={R * 1e3:.2f} mm, "
            f"sag={self._sag * 1e3:.3f} mm, "
            f"method={method}, "
            f"{self.n_sub_patches} patches)."
        )
        if method == "cartesian" and self._theta_max > np.pi / 4:
            print(
                f"  High curvature (theta_max={np.rad2deg(self._theta_max):.1f}°): "
                "patch sizes scale with the local Jacobian near the rim. "
                "Use method='radial' or normalize_patch_size=True for uniform patches."
            )

    def _compute_element_centers(self) -> np.ndarray:
        """Single element; centre is placed at the bowl's deepest point (origin)."""
        return np.array([[0.0, 0.0, 0.0]])

    def _build_subdivisions(
        self,
    ) -> Tuple[List[np.ndarray], float, List[int]]:
        """Subdivide the spherical cap using the chosen method."""
        if self.method == "radial":
            R = self.radius_of_curvature

            def sag(r):  # apex at z=0, rim at z=+sag (bowl opening toward +z)
                return R - np.sqrt(np.clip(R * R - r * r, 0.0, None))

            frames = subdivide_radial(
                sag,
                self.radius,
                self._n_rings,
                ratio_big_patches=self.ratio_big_patches,
                refine_factor=self.refine_factor,
            )
        else:
            R = self.radius_of_curvature
            R_ap = self.radius
            rbp = self.ratio_big_patches
            rf = self.refine_factor

            # Arc-length reparameterization: uniform grid in (sx, sy)
            # where x = R*sin(sx/R). This yields uniform patch sizes
            # even at high curvature (e.g. hemisphere).
            s_max = R * np.arcsin(R_ap / R)

            R_inner = rbp * R_ap
            R_accept = 1.005 * R_ap

            def surface_fn(sx: float, sy: float) -> np.ndarray:
                x = R * np.sin(sx / R)
                y = R * np.sin(sy / R)
                z = R - np.sqrt(max(R * R - x * x - y * y, 0.0))  # apex at z=0
                return np.array([x, y, z])

            def inside_fn(sx: float, sy: float) -> bool:
                x = R * np.sin(sx / R)
                y = R * np.sin(sy / R)
                return x * x + y * y <= R_inner * R_inner

            def accept_fn(sx: float, sy: float) -> bool:
                x = R * np.sin(sx / R)
                y = R * np.sin(sy / R)
                return x * x + y * y <= R_accept * R_accept

            frames = subdivide_cartesian(
                surface_fn,
                u_range=(-s_max, s_max),
                v_range=(-s_max, s_max),
                n_u=self.no_sub_diameter,
                n_v=self.no_sub_diameter,
                inside_fn=inside_fn,
                accept_fn=accept_fn,
                border_refine=rf,
                normal_sign=1.0,
                normalize_patch_size=self.normalize_patch_size,
            )

        self._sub_patch_frames = frames
        mean_area = float(np.mean(frames["wu"] * frames["wv"]))
        return frames["corners"], mean_area, frames["el_idx"]

    def _build_patch_frames(self) -> Dict:
        """Frames already built inside _build_subdivisions; just return them."""
        _ = self.sub_quad_verts  # ensures _build_subdivisions has run
        assert self._sub_patch_frames is not None
        return self._sub_patch_frames

    def __repr__(self) -> str:
        return (
            f"ConcaveCircularTransducer("
            f"diameter={self.diameter * 1e3:.2f} mm, "
            f"R={self.radius_of_curvature * 1e3:.2f} mm, "
            f"no_sub_diameter={self.no_sub_diameter}, "
            f"fc={self.fc / 1e6:.2f} MHz)"
        )


# ---------------------------------------------------------------------------
# ConvexCircularTransducer — spherically convex dome
# ---------------------------------------------------------------------------


class ConvexCircularTransducer(TransducerBase):
    """
    Spherically convex single-element transducer (dome / convex disc).

    The surface is a spherical dome that **bulges toward the propagation
    medium** (positive-z direction).  The convex surface diverges — its
    virtual focus is at ``z = -R`` (behind the transducer).

    ``radius_of_curvature_mm`` is the radius of curvature R of the dome
    (the value on a transducer datasheet).  The dome **apex sits at z = 0**, the
    virtual focus at ``z = -radius_of_curvature_mm`` behind the transducer, and the rim recedes
    to ``z = -sag``.  ``radius_of_curvature_mm = D/2`` gives a hemisphere.

    Surface z-profile (apex at z = 0, rim at z = -sag):

        sag = R - √(R² - (D/2)²)
        z(r) = √(R² - r²) - R    r = √(x² + y²) ≤ D/2

    Parameters
    ----------
    diameter_mm : float
        Outer diameter of the dome aperture in mm.
    radius_of_curvature_mm : float
        Radius of curvature R in mm (the datasheet focal length).  Must be ``>= D/2``
        (the aperture radius).  ``radius_of_curvature_mm = D/2`` = hemisphere.
    no_sub_diameter : int, default: 25
        Patches across the diameter. Each patch must stay in its
        own far field: side ≪ √(4·l·λ) at the range l of interest.
    method : {'cartesian', 'radial'}
        ``'cartesian'`` (default) or ``'radial'`` (preferred at high curvature).
    ratio_big_patches : float
        Fraction of surface with coarse patches.  Default ``0.85``.
    refine_factor : int
        Subdivision factor in the refined region.  Default ``3``.
    normalize_patch_size : bool, default: False
        If True, set patch widths to the arc-length step size, ignoring
        Jacobian stretch.  Produces uniform-sized patches.
    frequency_Hz : float, default: 1e6
        Centre frequency in Hz.
    """

    def __init__(
        self,
        *,
        diameter_mm: float,
        radius_of_curvature_mm: float,
        no_sub_diameter: int = 25,
        method: str = "cartesian",
        ratio_big_patches: float = 0.85,
        refine_factor: int = 3,
        normalize_patch_size: bool = False,
        frequency_Hz: float = 1e6,
    ) -> None:
        super().__init__()
        t0 = TIME()

        self.type = "convex_bowl"
        self.name = "ConvexCircularTransducer"

        validators.validate_positive(diameter_mm, "diameter_mm", strict=True)
        validators.validate_integer(no_sub_diameter, "no_sub_diameter", min_val=4)

        if radius_of_curvature_mm < diameter_mm / 2:
            raise ValueError(
                f"radius_of_curvature_mm ({radius_of_curvature_mm:.2f}) is a radius of "
                f"curvature and must be >= the aperture radius "
                f"({diameter_mm / 2:.2f} mm).  Use radius_of_curvature_mm = D/2 for a hemisphere."
            )
        if method not in ("radial", "cartesian"):
            raise ValueError("method must be 'radial' or 'cartesian'.")

        self.diameter = diameter_mm * 1e-3
        self.radius = self.diameter / 2
        self.no_sub_diameter = no_sub_diameter
        self.method = method
        self.ratio_big_patches = ratio_big_patches
        self.refine_factor = refine_factor
        self.normalize_patch_size = normalize_patch_size
        self.n_elements = 1

        # Radius of curvature = the datasheet focal length (Field II ``Rfocus``).
        # Apex at z=0; virtual focus at z=-R behind the dome.
        r_ap = self.radius
        R = radius_of_curvature_mm * 1e-3
        self.radius_of_curvature = R
        self._sag = R - np.sqrt(max(R * R - r_ap * r_ap, 0.0))

        self._theta_max = np.arcsin(r_ap / R)
        target_size = self.diameter / no_sub_diameter
        dtheta = target_size / R
        self._n_rings = max(3, round(self._theta_max / dtheta))

        self.elem_width = self.diameter
        self.elem_height = self.diameter
        self.no_sub_x = no_sub_diameter
        self.no_sub_y = no_sub_diameter

        self.fc = float(frequency_Hz)

        _ = self.sub_quad_verts
        print(
            f"ConvexCircularTransducer initialised in {TIME() - t0:.4f} s  "
            f"(diameter={diameter_mm:.2f} mm, "
            f"radius_of_curvature_mm={radius_of_curvature_mm:.2f} mm, "
            f"R={R * 1e3:.2f} mm, "
            f"sag={self._sag * 1e3:.3f} mm, "
            f"method={method}, "
            f"{self.n_sub_patches} patches)."
        )
        if method == "cartesian" and self._theta_max > np.pi / 4:
            print(
                f"  High curvature (theta_max={np.rad2deg(self._theta_max):.1f}°): "
                "patch sizes scale with the local Jacobian near the rim. "
                "Use method='radial' or normalize_patch_size=True for uniform patches."
            )

    def _compute_element_centers(self) -> np.ndarray:
        """Single element; centre placed at the aperture plane origin."""
        return np.array([[0.0, 0.0, 0.0]])

    def _build_subdivisions(
        self,
    ) -> Tuple[List[np.ndarray], float, List[int]]:
        """Subdivide the convex dome using the chosen method."""
        if self.method == "radial":
            R = self.radius_of_curvature

            def sag(r):  # apex at z=0, rim at z=-sag (dome bulging toward +z)
                return np.sqrt(np.clip(R * R - r * r, 0.0, None)) - R

            frames = subdivide_radial(
                sag,
                self.radius,
                self._n_rings,
                ratio_big_patches=self.ratio_big_patches,
                refine_factor=self.refine_factor,
            )
        else:
            R = self.radius_of_curvature
            R_ap = self.radius
            rbp = self.ratio_big_patches
            rf = self.refine_factor

            # Arc-length reparameterization: uniform grid in (sx, sy) where
            # x = R*sin(sx/R). Keeps Jacobian near 1 on-axis and avoids the
            # singularity (Jacobian → ∞) that the direct (x,y) grid produces
            # near the rim of high-curvature / hemisphere surfaces.
            s_max = R * np.arcsin(R_ap / R)
            R_inner = rbp * R_ap
            R_accept = 1.005 * R_ap

            def surface_fn(sx: float, sy: float) -> np.ndarray:
                x = R * np.sin(sx / R)
                y = R * np.sin(sy / R)
                z = np.sqrt(max(R * R - x * x - y * y, 0.0)) - R  # apex at z=0
                return np.array([x, y, z])

            def inside_fn(sx: float, sy: float) -> bool:
                x = R * np.sin(sx / R)
                y = R * np.sin(sy / R)
                return x * x + y * y <= R_inner * R_inner

            def accept_fn(sx: float, sy: float) -> bool:
                x = R * np.sin(sx / R)
                y = R * np.sin(sy / R)
                return x * x + y * y <= R_accept * R_accept

            frames = subdivide_cartesian(
                surface_fn,
                u_range=(-s_max, s_max),
                v_range=(-s_max, s_max),
                n_u=self.no_sub_diameter,
                n_v=self.no_sub_diameter,
                inside_fn=inside_fn,
                accept_fn=accept_fn,
                border_refine=rf,
                normal_sign=1.0,
                normalize_patch_size=self.normalize_patch_size,
            )

        self._sub_patch_frames = frames
        mean_area = float(np.mean(frames["wu"] * frames["wv"]))
        return frames["corners"], mean_area, frames["el_idx"]

    def _build_patch_frames(self) -> Dict:
        """Frames already built inside _build_subdivisions; just return them."""
        _ = self.sub_quad_verts
        assert self._sub_patch_frames is not None
        return self._sub_patch_frames

    def __repr__(self) -> str:
        return (
            f"ConvexCircularTransducer("
            f"diameter={self.diameter * 1e3:.2f} mm, "
            f"R={self.radius_of_curvature * 1e3:.2f} mm, "
            f"no_sub_diameter={self.no_sub_diameter}, "
            f"fc={self.fc / 1e6:.2f} MHz)"
        )


# ---------------------------------------------------------------------------
# FocusedCircularTransducer — curved in one axis only (line focus)
# ---------------------------------------------------------------------------


class FocusedCircularTransducer(TransducerBase):
    """
    Cylindrically focused single-element transducer (line focus).

    The aperture is a **circular disk** (not rectangular), curved along one
    axis only — either y (elevation, default) or x (lateral) — creating a
    cylindrical surface.  The resulting pressure field is focused along a
    line perpendicular to the curved axis.

    ``radius_of_curvature_mm`` is the radius of curvature R of the arc
    (the value on a transducer datasheet).  Must be ``>= D/2`` (the aperture radius).
    The rim is the ``z = 0`` datum (below), so the line focus, the centre of the arc
    where every patch is exactly R away, sits one sagitta shallower, at
    ``z = R - sag``.

    Typical use cases:

    * 2-D cross-sectional imaging with a fixed elevation focus.
    * Line-focused therapeutic ultrasound along a tissue region.
    * Single-element stand-in for the elevation lens of a linear array.

    The curvature follows Field II's lens convention (``xdc_focused_array``):
    the flat aperture face — the curved-axis rim — sits at ``z = 0`` and the
    surface dishes **back** toward the backing, so a point at coordinate
    ``val`` along the curved axis lies at

        z(val) = [R - √(R² - val²)] - sag ,   sag = R - √(R² - R_ap²)

    where ``val`` is the x- or y-coordinate of each patch corner (depending on
    ``focus_axis``) and ``R_ap`` the aperture radius. The centre line is the
    deepest point at ``z = -sag``; ``elevation_lens_sag`` exposes the sag so
    reception can add the lens transit to the RF time origin.

    Parameters
    ----------
    diameter_mm : float
        Outer diameter of the circular aperture in mm.
    radius_of_curvature_mm : float
        Radius of curvature R of the curved axis in mm (the datasheet focal
        length).  Must be ``>= D/2``.
    no_sub_diameter : int, default: 25
        Patches across the diameter. Each patch must stay in its
        own far field: side ≪ √(4·l·λ) at the range l of interest.
    ratio_big_patches : float
        Fraction of the radius filled with coarse patches.  Default ``0.85``.
    refine_factor : int
        Subdivision factor for boundary patches.  Default ``3``.
    focus_axis : {'y', 'x'}
        Which axis carries the curvature.  Default is ``'y'`` (elevation).
    frequency_Hz : float, default: 1e6
        Centre frequency in Hz.
    """

    def __init__(
        self,
        *,
        diameter_mm: float,
        radius_of_curvature_mm: float,
        no_sub_diameter: int = 25,
        ratio_big_patches: float = 0.85,
        refine_factor: int = 3,
        focus_axis: str = "y",
        frequency_Hz: float = 1e6,
    ) -> None:
        super().__init__()
        t0 = TIME()

        self.type = "cylindrical"
        self.name = "FocusedCircularTransducer"

        validators.validate_positive(diameter_mm, "diameter_mm", strict=True)
        validators.validate_integer(no_sub_diameter, "no_sub_diameter", min_val=4)
        validators.validate_integer(refine_factor, "refine_factor", min_val=1)

        if focus_axis not in ("x", "y"):
            raise ValueError("focus_axis must be 'x' or 'y'.")

        if radius_of_curvature_mm < diameter_mm / 2:
            raise ValueError(
                f"radius_of_curvature_mm ({radius_of_curvature_mm:.2f}) is a radius of "
                f"curvature and must be >= the aperture radius "
                f"({diameter_mm / 2:.2f} mm).  Use radius_of_curvature_mm = D/2 for a "
                "semicircular cylinder."
            )

        self.diameter = diameter_mm * 1e-3
        self.radius = self.diameter / 2
        self.focus_axis = focus_axis
        self.no_sub_diameter = no_sub_diameter
        self.ratio_big_patches = ratio_big_patches
        self.refine_factor = refine_factor
        self.n_elements = 1

        # Radius of curvature = the datasheet focal length (Field II ``Rfocus``).
        # Rim-referenced datum: face at z=0, centre line dished back to -sag.
        R = radius_of_curvature_mm * 1e-3
        self.radius_of_curvature = R
        self._sag = float(R - np.sqrt(max(R * R - self.radius**2, 0.0)))

        self.elem_width = self.diameter
        self.elem_height = self.diameter
        self.no_sub_x = no_sub_diameter
        self.no_sub_y = no_sub_diameter

        self.fc = float(frequency_Hz)

        _ = self.sub_quad_verts
        print(
            f"FocusedCircularTransducer initialised in {TIME() - t0:.4f} s  "
            f"(diameter={diameter_mm:.2f} mm, "
            f"radius_of_curvature_mm={radius_of_curvature_mm:.2f} mm, "
            f"R={R * 1e3:.2f} mm, axis={focus_axis}, "
            f"{self.n_sub_patches} patches)."
        )

    def _compute_element_centers(self) -> np.ndarray:
        """Single element centred at the origin."""
        return np.array([[0.0, 0.0, 0.0]])

    def _build_subdivisions(
        self,
    ) -> Tuple[List[np.ndarray], float, List[int]]:
        """
        Subdivide the cylindrical-cap aperture into correctly-framed flat patches.

        Surface equation (curved along ``focus_axis``):

            z(x, y) = [R - √(R² - val²)] - sag   where val = y (or x)

        Rim-referenced (Field II ``xdc_focused_array`` lens convention): the
        curved-axis rim (val = ±R_ap) sits at z = 0 and the centre line is the
        deepest point at z = -sag. Built with the centre line at z = 0 and then
        shifted by -sag.

        Uses :func:`subdivide_cartesian` so each patch has arc-length
        extents and tangents tangent to the cylindrical surface.
        Frames are stored in ``_sub_patch_frames`` as a side-effect.
        """
        R = self.radius_of_curvature
        R_ap = self.radius
        axis = self.focus_axis
        rbp = self.ratio_big_patches
        rf = self.refine_factor

        def surface_fn(x: float, y: float) -> np.ndarray:
            val = y if axis == "y" else x
            z = R - np.sqrt(max(R * R - val * val, 0.0))  # centre line at z=0
            return np.array([x, y, z])

        R_inner = rbp * R_ap
        R_accept = 1.005 * R_ap

        frames = subdivide_cartesian(
            surface_fn,
            u_range=(-R_ap, R_ap),
            v_range=(-R_ap, R_ap),
            n_u=self.no_sub_diameter,
            n_v=self.no_sub_diameter,
            inside_fn=lambda x, y: x * x + y * y <= R_inner * R_inner,
            accept_fn=lambda x, y: x * x + y * y <= R_accept * R_accept,
            border_refine=rf,
            normal_sign=1.0,
        )
        # Shift so the curved-axis rim lands at z = 0 (face plane) and the
        # centre line at z = -sag — the rim-referenced Field II lens datum.
        _shift_frames_z(frames, -self._sag)

        self._sub_patch_frames = frames
        mean_area = float(np.mean(frames["wu"] * frames["wv"]))
        return frames["corners"], mean_area, frames["el_idx"]

    def _default_elevation_lens_sag(self) -> float:
        """Centre-line recession (m) behind the face: ``R − √(R² − R_ap²)``.

        Same physics as the linear array's elevation lens: the RF time origin
        is referenced to the first-arriving rim, but the geometrically focused
        echo peaks one lens transit later, so reception adds this sag.
        """
        return self._sag

    def _build_patch_frames(self) -> Dict:
        """Frames already built inside _build_subdivisions; just return them."""
        _ = self.sub_quad_verts
        assert self._sub_patch_frames is not None
        return self._sub_patch_frames

    def __repr__(self) -> str:
        return (
            f"FocusedCircularTransducer("
            f"diameter={self.diameter * 1e3:.2f} mm, "
            f"R={self.radius_of_curvature * 1e3:.2f} mm, "
            f"axis={self.focus_axis}, "
            f"no_sub_diameter={self.no_sub_diameter}, "
            f"fc={self.fc / 1e6:.2f} MHz)"
        )
