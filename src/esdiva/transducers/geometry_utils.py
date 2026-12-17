"""
Shared geometry computation utilities for transducers.

This module provides common geometric operations such as element center
computation, subdivision generation, and mesh creation that are reused
across all transducer types.
"""

import numpy as np
from typing import Callable, List, Optional, Tuple
import pyvista as pv


def arc_apodization(
    centers_m: np.ndarray,
    normals: np.ndarray,
    radius_m: float,
    focus_m: np.ndarray,
    f_over_d: float,
    apodization_type: str,
) -> np.ndarray:
    """Sub-aperture apodization of a convex (arc) array, F/D as on a flat array.

    F/D keeps its usual meaning, focal distance over aperture width. The aperture is
    centred on the point of the arc that faces the focus (on the line from the centre
    of curvature through the focus); the focal distance is the range r from that
    point to the focus, and the width is measured along the arc. Element e, at an
    angle α_e from that line, takes part when R·α_e <= r/(2·F/D), weighted by the
    window across it. On a flat array this is |x_e − x_f| <= z_f/(2·F/D).

    Parameters
    ----------
    centers_m : (E, 3) numpy.ndarray
        Element centres (m).
    normals : (E, 3) numpy.ndarray
        Element unit normals, into the medium (radial on the arc).
    radius_m : float
        Radius of curvature of the arc (m).
    focus_m : (3,) numpy.ndarray
        Focus (m).
    f_over_d : float
        F-number (focal distance / aperture width).
    apodization_type : {"none", "rect", "hanning", "hamming"}
        Window shape. ``"none"`` returns uniform full-aperture weights.

    Returns
    -------
    (E,) numpy.ndarray
        Per-element weights, zero outside the aperture.

    Raises
    ------
    ValueError
        If the focus is not in front of the arc or no element falls in the aperture.
    """
    if apodization_type == "none":
        return np.ones(len(centers_m), dtype=float)
    center = np.mean(centers_m - radius_m * normals, axis=0)  # Centre of curvature.
    to_focus = np.asarray(focus_m, dtype=float) - center
    r = np.linalg.norm(to_focus) - radius_m  # Range from the arc to the focus.
    if r <= 0:
        raise ValueError("The focus must lie in front of the convex array.")
    alpha = np.arccos(np.clip(normals @ (to_focus / np.linalg.norm(to_focus)), -1, 1))
    u = radius_m * alpha / (r / (2 * f_over_d))  # 0 facing the focus, 1 at the edge.
    inside = u <= 1.0
    if not inside.any():
        raise ValueError("No element falls inside the F/D aperture.")
    u = np.minimum(u, 1.0)
    shape = {
        "rect": np.ones_like(u),
        "hanning": 0.5 + 0.5 * np.cos(np.pi * u),
        "hamming": 0.54 + 0.46 * np.cos(np.pi * u),
    }[apodization_type]
    return np.where(inside, shape, 0.0)


def windowed_apodization_1d(
    n_elements: int,
    pitch_m: float,
    x_foc_m: float,
    z_foc_m: float,
    f_over_d: float,
    apodization_type: str,
) -> np.ndarray:
    """Windowed sub-aperture apodization for a 1-D array (linear / convex).

    The active aperture spans the F-number footprint ``D = |z_foc| / (F/D)``; the
    window (``rect`` / ``hanning`` / ``hamming``) is sized to the nearest number of
    elements covering ``D`` (parity matched to ``n_elements`` so an odd array keeps a
    centre element) and slid so its centre lands on the element nearest the lateral
    focus ``x_foc``.

    Centring is parity-symmetric: ``offset = (N - N_virt)//2 + round(x_foc/pitch)``
    puts the window middle on the array middle for both even and odd ``N`` (an on-axis
    focus therefore yields a strictly symmetric profile — the physical requirement).

    Parameters
    ----------
    n_elements : int
        Number of array elements ``N``.
    pitch_m : float
        Element-to-element spacing in metres.
    x_foc_m, z_foc_m : float
        Lateral and axial focus coordinates in metres.
    f_over_d : float
        F-number (focal length / aperture). Sets the active-aperture width.
    apodization_type : {"none", "rect", "hanning", "hamming"}
        Window shape. ``"none"`` returns uniform full-aperture weights.

    Returns
    -------
    (n_elements,) numpy.ndarray
        Per-element apodization weights (zero outside the active sub-aperture).
    """
    N = int(n_elements)
    if apodization_type == "none":
        return np.ones(N, dtype=float)

    # Active-aperture width D → element count, parity-matched to N (keeps a centre
    # element for odd arrays), clamped to the physical aperture.
    D = abs(z_foc_m) / f_over_d
    n_virt = int(round((D / (N * pitch_m)) * N / 2) * 2 + (N % 2))
    n_virt = max(1, min(n_virt, N))

    if apodization_type == "rect":
        wins = np.ones(n_virt)
    elif apodization_type == "hanning":
        wins = np.hanning(n_virt)
    else:  # hamming
        wins = np.hamming(n_virt)

    # Slide the window so its centre sits on the element nearest x_foc.
    offset = (N - n_virt) // 2 + int(np.round(x_foc_m / pitch_m))
    # Clamp the window CENTRE to the physical aperture [0, N-1]: the profile
    # centre a_xc tracks the lateral focus but stops at the edge element when the
    # focus steers past the aperture. A focus beyond the array then yields a full
    # edge sub-aperture (window butted against the last element), not a thin
    # sliver of the window sliding off the array entirely.
    half = (n_virt - 1) // 2
    center = min(max(offset + half, 0), N - 1)
    offset = center - half
    idxs = np.arange(n_virt) + offset
    valid = (idxs >= 0) & (idxs < N)
    apod = np.zeros(N, dtype=float)
    apod[idxs[valid]] = wins[valid]
    return apod


def elevation_profile_quads(
    width_m: float,
    height_m: float,
    no_sub_x: int,
    no_sub_y: int,
    sag_m: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> Tuple[List[np.ndarray], float, float]:
    """Tile one rectangular element whose face is curved along elevation: ``z = sag(y)``.

    An elevation lens bends the element surface only along its height (y); along its
    width (x) it stays straight, so the face is a cylinder of any cross-section.
    The SIR needs that surface as small flat rectangles, so the profile is cut into
    ``no_sub_y`` strips of EQUAL ARC LENGTH (each strip sees the same share of the
    curved face; for a circular arc this is the equal-angle split of Field II
    ``xdc_focused_array``) and ``no_sub_x`` straight cuts across the width.

    Datum: the two rims (``y = ±height/2``) are averaged onto ``z = 0`` — the element
    face plane a beamformer measures depth from. A concave (converging) profile then
    dishes back to ``z < 0`` at the centre, a convex (diverging) one bulges to ``z > 0``.

    Parameters
    ----------
    width_m : float
        Element width along x (lateral), in metres.
    height_m : float
        Element height along y (elevation), in metres.
    no_sub_x : int
        Patches across the width.
    no_sub_y : int
        Patches along the curved height.
    sag_m : callable, optional
        Surface profile ``y_m (ndarray) -> z_m (ndarray)`` in metres, ``+z`` toward the
        medium. ``None`` is a flat face.

    Returns
    -------
    quads : list[(4, 3) numpy.ndarray]
        Patch corners in the element's own frame (centre at ``x = y = 0``).
    patch_area : float
        Nominal patch area, width step times arc-length step (m²).
    centre_offset : float
        Signed lens sag ``−z(y = 0)`` after the rim datum, in metres: positive when
        the centre is recessed (concave), negative when it protrudes (convex), 0 flat.
    """
    xs = np.linspace(-width_m / 2, width_m / 2, no_sub_x + 1)
    if sag_m is None:
        ys = np.linspace(-height_m / 2, height_m / 2, no_sub_y + 1)
        zs = np.zeros_like(ys)
        arc_dy, centre_offset = height_m / no_sub_y, 0.0
    else:

        def surface(y):
            return np.asarray(sag_m(np.asarray(y, dtype=float)), dtype=float)

        # Arc length s(y) from a dense polyline; invert it to place equal-arc nodes.
        y_dense = np.linspace(-height_m / 2, height_m / 2, 8193)
        z_dense = surface(y_dense)
        if not np.all(np.isfinite(z_dense)):
            raise ValueError("elevation profile returned non-finite z values.")
        s = np.concatenate(
            [[0.0], np.cumsum(np.hypot(np.diff(y_dense), np.diff(z_dense)))]
        )
        ys = np.interp(np.linspace(0.0, s[-1], no_sub_y + 1), s, y_dense)
        z_rim = 0.5 * float(surface(np.array([-height_m / 2, height_m / 2])).sum())
        zs = surface(ys) - z_rim
        arc_dy = s[-1] / no_sub_y
        centre_offset = z_rim - float(surface(np.array([0.0]))[0])

    quads = [
        np.array(
            [
                [xs[i], ys[j], zs[j]],
                [xs[i + 1], ys[j], zs[j]],
                [xs[i + 1], ys[j + 1], zs[j + 1]],
                [xs[i], ys[j + 1], zs[j + 1]],
            ]
        )
        for i in range(no_sub_x)
        for j in range(no_sub_y)
    ]
    return quads, (width_m / no_sub_x) * arc_dy, centre_offset


def circular_elevation_sag(radius_m: float) -> Callable[[np.ndarray], np.ndarray]:
    """Cylindrical lens of SIGNED radius ``R`` as a profile ``z(y)`` (metres).

    ``R > 0`` is concave (converging, rims raised above the centre), ``R < 0`` convex
    (diverging). Feed it to `elevation_profile_quads`, which puts the rims at ``z = 0``.

    Parameters
    ----------
    radius_m : float
        Signed radius of curvature in metres.

    Returns
    -------
    callable
        ``y_m -> z_m`` lens profile.
    """
    radius, curve = abs(radius_m), float(np.sign(radius_m))
    return lambda y: curve * (radius - np.sqrt(np.clip(radius**2 - y**2, 0, None)))


def elevation_sag_from_inputs(
    elevation_radius_mm: Optional[float],
    elevation_profile_mm: Optional[Callable[[np.ndarray], np.ndarray]],
    element_height_mm: float,
    no_sub_y: int,
) -> Optional[Callable[[np.ndarray], np.ndarray]]:
    """Turn an array's lens arguments into one SI profile ``y_m -> z_m`` (or ``None``).

    `elevation_radius_mm` (signed radius) is the circular special case of
    `elevation_profile_mm` (free ``y_mm -> z_mm`` shape); at most one may be given.
    A curved face needs ``no_sub_y >= 2`` or the patches cannot follow it.

    Parameters
    ----------
    elevation_radius_mm : float, optional
        Signed lens radius in mm (``+`` concave, ``-`` convex); ``None``/0 is flat.
    elevation_profile_mm : callable, optional
        Free lens shape ``y_mm -> z_mm``.
    element_height_mm : float
        Element height in mm (the arc must span it).
    no_sub_y : int
        Patches along the height.

    Returns
    -------
    callable or None
        Profile in metres, or ``None`` for a flat face.
    """
    if elevation_radius_mm and elevation_profile_mm is not None:
        raise ValueError("Give elevation_radius_mm OR elevation_profile_mm, not both.")
    if not elevation_radius_mm and elevation_profile_mm is None:
        return None
    if no_sub_y < 2:
        raise ValueError(
            "An elevation lens needs no_sub_y >= 2 to model the curved surface."
        )
    if elevation_profile_mm is not None:
        f = elevation_profile_mm
        return lambda y: np.asarray(f(np.asarray(y) * 1e3), dtype=float) * 1e-3
    assert elevation_radius_mm is not None  # narrowed by the early returns above
    # Only the MAGNITUDE is constrained: an arc of radius below the half-height
    # cannot span the element.
    if abs(elevation_radius_mm) < element_height_mm / 2:
        raise ValueError(
            f"|elevation_radius_mm| = {abs(elevation_radius_mm)} mm is smaller than half "
            f"the element height ({element_height_mm / 2} mm): an arc of that radius "
            "cannot span the element."
        )
    return circular_elevation_sag(elevation_radius_mm * 1e-3)


def create_mesh_from_quads(
    sub_quad_verts: List[np.ndarray],
    sub_el_idx: List[int],
    scalars_apodization: np.ndarray,
    scalars_delays: np.ndarray,
    scale_to_mm: bool = True,
) -> pv.PolyData:
    """
    Create a PyVista PolyData mesh from subdivision quads.

    Parameters
    ----------
    sub_quad_verts : list of ndarray
        List of quad vertices (each shape (4, 3)).
    sub_el_idx : list of int
        Element index for each quad.
    scalars_apodization : ndarray, shape (n_elements,)
        Apodization weights per element.
    scalars_delays : ndarray, shape (n_elements,)
        Delays per element (in seconds).
    scale_to_mm : bool, optional
        If True, scale coordinates from meters to millimeters. Default is True.

    Returns
    -------
    pyvista.PolyData
        Mesh with apodization and delays as cell data.
    """
    verts = []
    faces = []
    cell_apodization = []
    cell_delays = []

    pt_index = 0
    for quad, el_idx in zip(sub_quad_verts, sub_el_idx):
        # Add quad vertices
        verts.extend(quad.tolist())

        # Create face: [4, p0, p1, p2, p3] (VTK format)
        face = [4, pt_index, pt_index + 1, pt_index + 2, pt_index + 3]
        faces.append(face)

        # Add cell data
        cell_apodization.append(scalars_apodization[el_idx])
        cell_delays.append(scalars_delays[el_idx])

        pt_index += 4

    # Create mesh
    verts_array = np.array(verts)
    if scale_to_mm:
        verts_array *= 1e3  # Convert m to mm

    faces_flat = np.hstack(faces)
    mesh = pv.PolyData(verts_array, faces_flat)

    # Attach scalar data
    mesh.cell_data["Apodization"] = np.array(cell_apodization)
    mesh.cell_data["Delays"] = np.array(cell_delays)

    return mesh


def rotation_matrix_z_to_normal(normal: np.ndarray) -> np.ndarray:
    """
    Compute the 3×3 rotation matrix that rotates (0, 0, 1) onto ``normal``.

    Used when placing mono-element transducers at arbitrary orientations inside
    a ``CustomTransducer``.  The rotation is the minimal-angle rotation about
    the axis perpendicular to both vectors (Rodrigues' formula).

    Parameters
    ----------
    normal : ndarray, shape (3,)
        Target direction vector (need not be normalised).

    Returns
    -------
    ndarray, shape (3, 3)
        Orthogonal rotation matrix R such that R @ [0,0,1] ≈ normal/|normal|.
    """
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    z = np.array([0.0, 0.0, 1.0])

    cross = np.cross(z, n)
    sin_theta = np.linalg.norm(cross)
    cos_theta = np.dot(z, n)

    if sin_theta < 1e-10:
        # Vectors are (anti-)parallel
        if cos_theta > 0:
            return np.eye(3)
        # Flip: rotate 180° about x-axis
        return np.diag([1.0, -1.0, -1.0])

    k = cross / sin_theta  # unit rotation axis
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    # Rodrigues: R = I + sin(θ)·K + (1 - cos(θ))·K²
    return np.eye(3) + sin_theta * K + (1.0 - cos_theta) * (K @ K)


def transform_patches(
    quads: List[np.ndarray],
    rotation: np.ndarray,
    translation_m: np.ndarray,
) -> List[np.ndarray]:
    """
    Apply a rigid-body transform (rotation then translation) to a list of quads.

    Parameters
    ----------
    quads : list of ndarray (4, 3)
        Patch vertices in metres.
    rotation : ndarray (3, 3)
        Rotation matrix.
    translation_m : ndarray (3,)
        Translation vector in metres.

    Returns
    -------
    list of ndarray (4, 3)
        Transformed patch vertices.
    """
    transformed = []
    for quad in quads:
        rotated = (rotation @ quad.T).T  # shape (4, 3)
        transformed.append(rotated + translation_m)
    return transformed
