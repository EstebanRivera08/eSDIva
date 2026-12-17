"""
Base class for all eSDIva transducer types.

Every transducer is built from rectangular patches that approximate the
physical aperture. Subclasses implement the geometry (element centers and
subdivision patches); this base class provides the shared simulation
interface: delay computation, apodization, visualization, and state
management.
"""

import copy
import warnings
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

from . import geometry_utils, validators


def _finish_plotter(plotter: pv.Plotter, jupyter_backend: Optional[str]) -> None:
    """Add axes and a labelled mm grid to a transducer scene, then display it."""
    plotter.add_axes()
    plotter.show_grid(
        font_size=10,
        xtitle="X (mm)",
        ytitle="Y (mm)",
        ztitle="Z (mm)",
        n_xlabels=3,
        n_ylabels=3,
        n_zlabels=3,
    )
    if jupyter_backend is not None:
        plotter.show(jupyter_backend=jupyter_backend)
    else:
        plotter.show()


class TransducerBase(ABC):
    """
    Abstract base class for all transducer types.

    Subclasses must implement:
      - ``_compute_element_centers()`` -> element positions in 3-D space
      - ``_build_subdivisions()``      -> rectangular patch geometry

    Everything else (delay law, apodization setter/getter, mesh generation,
    visualization, state dict) is provided here and shared by all types.

    Attributes
    ----------
    type : str
        Short type identifier (e.g. ``'linear'``, ``'matrix'``, ``'circular'``).
    name : str
        Human-readable class name.
    n_elements : int
        Number of independently controlled elements (1 for mono-element types).
    elem_width : float
        Characteristic element width in metres (used for patch-size reporting).
    elem_height : float
        Characteristic element height in metres.
    no_sub_x, no_sub_y : int
        Subdivision count along each axis (controls simulation accuracy).
    fc : float
        Centre frequency in Hz (required by the eSDIva simulator).
    c : float
        Speed of sound (m/s, default 1540) the transducer uses on its own: delay
        laws without a ``c`` argument and the lens-centre fit. Simulators and `DAS`
        take their own ``c``; keep them equal.
    transform_matrix : (4, 4) numpy.ndarray
        Where the array sits: every `transform`/`aim` applied so far, composed
        (rotation, then translation in mm). The identity at rest, where every array
        faces +z with its face at z = 0.
    """

    def __init__(self) -> None:
        # Filled in by subclasses before __init__ returns
        self.type: str = "unknown"
        self.name: str = "TransducerBase"
        self.n_elements: int = 0
        self.elem_width: float = 0.0
        self.elem_height: float = 0.0
        self.no_sub_x: int = 1
        self.no_sub_y: int = 1
        self.fc: float = 1e6
        self.c: float = 1540.0

        # State
        self._apodization: Optional[np.ndarray] = None
        # None (all ones), one weight per patch, or w(x_mm, y_mm) of patch position.
        self._patch_apodization: Optional[Union[np.ndarray, Callable[..., Any]]] = None
        self._delays: Optional[np.ndarray] = None
        self._elevation_lens_sag: Optional[float] = None  # user override (m)
        self.apodization_type: Optional[str] = None
        self.FoverD: Optional[float] = None
        self._impulse_response: Optional[np.ndarray] = None
        self._excitation: Optional[np.ndarray] = None
        self._baffle: str = "rigid"
        # Where the array sits: the 4×4 of every `transform`/`aim` applied so far
        # (rotation, then translation in mm, as `transform` takes it); the identity
        # at rest, where every array faces +z with its face at z = 0.
        self.transform_matrix: np.ndarray = np.eye(4)

        # Geometry cache (populated lazily)
        self._element_centers: Optional[np.ndarray] = None
        self._sub_quad_verts: Optional[List[np.ndarray]] = None
        self._sub_area: Optional[float] = None
        self._sub_el_idx: Optional[List[int]] = None
        self._sub_patch_frames: Optional[Dict] = None

    # ------------------------------------------------------------------
    # Lazy-loaded geometry properties
    # ------------------------------------------------------------------

    @property
    def element_centers(self) -> np.ndarray:
        """3-D element centre positions, shape ``(n_elements, 3)`` in metres.

        Returns
        -------
        ndarray
            Array of shape ``(n_elements, 3)`` with element positions in metres.
        """
        if self._element_centers is None:
            self._element_centers = self._compute_element_centers()
        return self._element_centers

    @property
    def element_normals(self) -> np.ndarray:
        """Unit normal of each element, pointing into the medium, shape ``(n_elements, 3)``.

        The area-weighted mean of the element's patch normals: ``+z`` for a flat
        array at rest, tilted outward on a convex array, and moved with the probe by
        `transform`. It defines which way an element "looks", e.g. for an F-number
        acceptance cone.

        Returns
        -------
        ndarray
            Array of shape ``(n_elements, 3)`` with unit vectors.
        """
        frames = self.sub_patch_frames
        area = np.asarray(frames["wu"], np.float64) * np.asarray(
            frames["wv"], np.float64
        )
        weighted = np.asarray(frames["normals"], np.float64) * area[:, None]
        normals = np.zeros((self.n_elements, 3))
        np.add.at(normals, np.asarray(self.sub_el_idx), weighted)
        return normals / np.linalg.norm(normals, axis=1, keepdims=True)

    @property
    def element_lens_centers(self) -> np.ndarray:
        """Point each element's wave appears to start from, ``(n_elements, 3)`` in m.

        Together with `element_lens_delays` it describes each element's wave for a
        beamformer: the wave reaches a point r at ``τ + |r − r_c|/c``. A flat element's
        wave starts from its centre at t = 0. A diverging lens cap
        (`RadialProfileTransducer`) seems to send it from a *phase centre* behind its
        face, found from its own field, not from its shape. A converging cap is a
        point at its deepest face point: nothing starts at its focus, and timing from
        there would fail outside the focusing cone.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(n_elements, 3)``; equals `element_centers` for flat
            elements. Follows `transform` and `aim`.
        """
        # The centre sits a fixed distance along each element's normal, so it moves
        # with the element.
        return self.element_centers + self._element_lens()[0][:, None] * (
            self.element_normals
        )

    @property
    def element_lens_delays(self) -> np.ndarray:
        """Time each element's wave passes its `element_lens_centers`, ``(n_elements,)`` in s.

        Zero for a flat element (the wave starts at its centre when it fires) and for
        a converging cap (timed from its deepest face point). Negative for a diverging
        cap: the wave seems to have left the point behind the face before t = 0.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(n_elements,)``.
        """
        return self._element_lens()[1]

    def _element_lens(self) -> Tuple[np.ndarray, np.ndarray]:
        """Each element's lens center as (distance along its normal from its centre,
        m; delay, s), both ``(n_elements,)``. Flat elements: zeros. Lensed
        transducers override this one method."""
        return np.zeros(self.n_elements), np.zeros(self.n_elements)

    @property
    def elevation_lens_sag(self) -> float:
        """SIGNED offset (m) of a cylindrical elevation lens surface at its centre.

        Zero for flat/unfocused apertures. For a lens of radius ``|R|`` and element
        height ``h`` the magnitude is the sagitta ``|R| − √(R² − (h/2)²)``, and
        the SIGN says which way the surface curves relative to the rim, which is
        held at ``z = 0``:

        - **positive** — concave (converging), centre recessed to ``z = −sag``.
          Every path to a target is one sagitta LONGER than the ``z = 0`` plane
          implies.
        - **negative** — convex (diverging), centre protruding to ``z = +|sag|``.
          Every path is that much SHORTER.

        Reception subtracts this signed value (divided by ``c``, once per aperture)
        from the beamforming time reference, so an echo still lands at its true
        geometric depth for a concave lens, a convex lens, or a flat aperture
        alike. Getting the sign wrong does not distort the image — it displaces it
        bodily in depth by twice the sagitta, which is easy to mistake for a
        calibration error.

        Settable: assign a value in metres to override the geometric default —
        needed for imported geometries (e.g. a Field II ``xdc_focused_array``
        probe) whose lens curvature is present in the patches but whose focal
        parameters are not known to eSDIva. Assign ``None`` to restore the
        default. Subclasses with a native lens supply the default via
        ``_default_elevation_lens_sag``.

        Returns
        -------
        float
            Signed lens sag in metres (0.0 for flat/unfocused apertures).
        """
        if self._elevation_lens_sag is not None:
            return self._elevation_lens_sag
        return self._default_elevation_lens_sag()

    @elevation_lens_sag.setter
    def elevation_lens_sag(self, value: Optional[float]) -> None:
        """Override the lens sag in metres (``None`` restores the geometric default).

        Parameters
        ----------
        value : float or None
            Signed lens sag in metres — positive for a concave (converging)
            surface, negative for a convex (diverging) one — or ``None`` to
            restore the subclass geometric default.
        """
        if value is None:
            self._elevation_lens_sag = None
            return
        v = float(value)
        if not np.isfinite(v):
            raise ValueError(f"elevation_lens_sag must be finite, got {v}.")
        self._elevation_lens_sag = v

    def _default_elevation_lens_sag(self) -> float:
        """Geometric lens sag (m) of this transducer type; 0 for flat apertures."""
        return 0.0

    @property
    def sub_quad_verts(self) -> List[np.ndarray]:
        """List of quad-vertex arrays ``(4, 3)`` for every patch, in metres.

        Returns
        -------
        list of ndarray
            Each element is a ``(4, 3)`` array of corner positions.
        """
        if self._sub_quad_verts is None:
            self._sub_quad_verts, self._sub_area, self._sub_el_idx = (
                self._build_subdivisions()
            )
        return self._sub_quad_verts

    @property
    def sub_area(self) -> float:
        """Patch area in m² (same for all patches in a uniform grid).

        Returns
        -------
        float
            Area of each sub-patch in square metres.
        """
        if self._sub_area is None:
            _ = self.sub_quad_verts  # trigger lazy load
        assert self._sub_area is not None
        return self._sub_area

    @property
    def sub_el_idx(self) -> List[int]:
        """Element index for each patch; maps patch to parent element.

        Returns
        -------
        list of int
            Index of the parent element for each sub-patch.
        """
        if self._sub_el_idx is None:
            _ = self.sub_quad_verts
        assert self._sub_el_idx is not None
        return self._sub_el_idx

    @property
    def n_sub_patches(self) -> int:
        """Total number of rectangular sub-patches across all elements.

        Returns
        -------
        int
            Number of sub-patches.
        """
        return len(self.sub_quad_verts)

    @property
    def sub_patch_frames(self) -> Dict:
        """Per-patch rigid-body frames used by the SIR kernel.

        Returns a dict with keys ``centers``, ``normals``, ``tangents_u``,
        ``tangents_v``, ``wu``, ``wv`` — all ndarrays indexed by patch.

        For flat transducers the default implementation computes frames from
        the vertex edge vectors (``v[1]-v[0]`` and ``v[3]-v[0]``), which is
        exact for any flat, arbitrarily-oriented patch.  Curved transducers
        override ``_build_patch_frames`` to return surface-accurate frames
        derived from the parametric surface equations.

        Returns
        -------
        dict
            Patch-frame arrays keyed by ``centers``, ``normals``, etc.
        """
        if self._sub_patch_frames is None:
            self._sub_patch_frames = self._build_patch_frames()
        return self._sub_patch_frames

    def _build_patch_frames(self) -> Dict:
        """
        Default patch-frame builder for **flat** transducers.

        Computes each patch's local frame directly from its corner vertices:

        * ``tangent_u`` = normalised ``v[1] - v[0]``  (first edge)
        * ``tangent_v`` = ``v[3] - v[0]`` orthogonalised against ``tangent_u``
        * ``normal``    = ``tangent_u × tangent_v``
        * ``wu``        = ``‖v[1] - v[0]‖``
        * ``wv``        = ``‖v[3] - v[0]‖``

        This is exact for truly flat patches and gives a good approximation
        for very gently curved surfaces.  Subclasses whose geometry is
        significantly curved should override this method (or set
        ``_sub_patch_frames`` as a side-effect inside ``_build_subdivisions``).
        """
        verts = self.sub_quad_verts
        centers = np.array([v.mean(axis=0) for v in verts], dtype=np.float64)

        e_u = np.array([v[1] - v[0] for v in verts], dtype=np.float64)
        e_v = np.array([v[3] - v[0] for v in verts], dtype=np.float64)

        wu = np.linalg.norm(e_u, axis=1).astype(np.float32)
        wv = np.linalg.norm(e_v, axis=1).astype(np.float32)

        # Normalise u-tangents
        tu = e_u / np.where(wu[:, None] > 1e-30, wu[:, None], 1.0)

        # Gram-Schmidt: orthogonalise v-tangents against u-tangents
        tv_raw = e_v / np.where(wv[:, None] > 1e-30, wv[:, None], 1.0)
        tv = tv_raw - np.einsum("ij,ij->i", tv_raw, tu)[:, None] * tu
        tv_len = np.linalg.norm(tv, axis=1, keepdims=True)
        tv /= np.where(tv_len > 1e-30, tv_len, 1.0)

        normals = np.cross(tu, tv)

        return {
            "centers": centers,
            "normals": normals,
            "tangents_u": tu,
            "tangents_v": tv,
            "wu": wu,
            "wv": wv,
        }

    # ------------------------------------------------------------------
    # State properties: apodization and delays
    # ------------------------------------------------------------------

    @property
    def apodization(self) -> np.ndarray:
        """Per-element apodization weights, shape ``(n_elements,)``.

        Fraction of the full drive, in [-1, 1]; a negative weight drives that
        element with inverted polarity.

        Returns
        -------
        ndarray
            Apodization weights for each element.
        """
        if self._apodization is None:
            self._apodization = np.ones(self.n_elements, dtype=float)
        return self._apodization

    @property
    def patch_apodization(self) -> np.ndarray:
        """Weight of every patch inside its element, shape ``(n_sub_patches,)``.

        `apodization` is what the scanner sets per channel and per transmit; this
        is how sensitive each part of an element's face is, fixed by construction:
        a taper towards the ends of a row-column bar ("roll-off" or integrated
        apodization, which quiets the edge waves those ends send), a shaded
        elevation, a ring that is not driven. A patch radiates (and listens) with
        ``apodization[element] × patch_apodization[patch]``. All ones by default.

        Set it as one weight per patch ``(n_sub_patches,)`` (the order of
        `sub_quad_verts`), as ``(n_elements, M)`` when every element has M
        patches, or as a function ``w(x_mm, y_mm)`` of each patch centre's offset
        from its element centre in the array's own frame (x across the elements, y
        along elevation, so along the bar for `RowColumnAddressedTransducer`
        `.columns` and `.rows`). The function form fits any probe and survives
        `transform`; ``None`` restores all ones.

        Returns
        -------
        numpy.ndarray
            Weights in [-1, 1], shape ``(n_sub_patches,)``.
        """
        w = self._patch_apodization
        if w is None:
            return np.ones(self.n_sub_patches)
        if not isinstance(w, np.ndarray):  # A function of patch position.
            idx = np.asarray(self.sub_el_idx)
            centres = self.to_local(np.asarray(self.sub_patch_frames["centers"]))
            offset = (centres - self.to_local(self.element_centers)[idx]) * 1e3
            w = np.broadcast_to(w(offset[:, 0], offset[:, 1]), idx.shape)
        return validators.validate_apodization_weights(
            np.asarray(w, dtype=float), self.n_sub_patches, name="patch_apodization"
        )

    @patch_apodization.setter
    def patch_apodization(self, weights) -> None:
        """Set the patch weights: an array, ``(n_elements, M)``, a function or None.

        Parameters
        ----------
        weights : numpy.ndarray, callable or None
            ``(n_sub_patches,)`` or ``(n_elements, M)`` weights in [-1, 1], or
            ``w(x_mm, y_mm)`` of the patch offset from its element centre.

        Raises
        ------
        ValueError
            If the shape does not match the patches or a weight lies outside [-1, 1].
        """
        if weights is None or callable(weights):
            self._patch_apodization = weights
            return
        w = np.asarray(weights, dtype=float)
        if w.ndim == 2:  # (n_elements, M): row e holds element e's patches in order.
            idx = np.asarray(self.sub_el_idx)
            counts = np.bincount(idx, minlength=self.n_elements)
            if w.shape != (self.n_elements, counts[0]) or np.any(counts != counts[0]):
                raise ValueError(
                    f"patch_apodization {w.shape} needs every element to have "
                    f"{w.shape[1]} patches and one row per element ({self.n_elements})."
                )
            flat = np.empty(idx.size)
            for e in range(self.n_elements):
                flat[idx == e] = w[e]
            w = flat
        self._patch_apodization = validators.validate_apodization_weights(
            w, self.n_sub_patches, name="patch_apodization"
        )

    @apodization.setter
    def apodization(self, weights: np.ndarray) -> None:
        """Set per-element apodization weights.

        Parameters
        ----------
        weights : ndarray
            Apodization weights, shape ``(n_elements,)``.
        """
        self._apodization = validators.validate_apodization_weights(
            weights, self.n_elements
        )

    @property
    def delays(self) -> np.ndarray:
        """Per-element delays in seconds, shape ``(n_elements,)``.

        Returns
        -------
        ndarray
            Delay values for each element in seconds.
        """
        if self._delays is None:
            self._delays = np.zeros(self.n_elements, dtype=float)
        return self._delays

    @delays.setter
    def delays(self, delay_values: np.ndarray) -> None:
        """Set per-element delays.

        Parameters
        ----------
        delay_values : ndarray
            Delays in seconds, shape ``(n_elements,)``.
        """
        self._delays = validators.validate_delays(delay_values, self.n_elements)

    @property
    def tx_N_active(self) -> int:
        """Number of elements with non-zero apodization.

        Returns
        -------
        int
            Count of active elements.
        """
        return int(np.sum(self.apodization != 0))

    @property
    def impulse_response(self) -> Optional[np.ndarray]:
        """Electromechanical impulse response of the transducer element.

        1-D float32 array sampled at the simulation sampling frequency.
        Represents the electrical-to-acoustic (TX) or acoustic-to-electrical
        (RX) transfer function. Applied via convolution in the frequency domain.

        None = ideal (delta function) — no filtering.

        Returns
        -------
        ndarray or None
            Impulse response array of shape ``(L_ir,)``, or None.
        """
        return self._impulse_response

    @impulse_response.setter
    def impulse_response(self, value: Optional[np.ndarray]) -> None:
        """Set impulse response; converts to 1-D float32 or stores None.

        Parameters
        ----------
        value : ndarray or None
            Impulse response to store. Converted to float32 and ravelled.
        """
        if value is not None:
            value = np.asarray(value, dtype=np.float32).ravel()
        self._impulse_response = value

    @property
    def baffle(self) -> str:
        """Baffle around the aperture: ``"rigid"`` (default) or ``"soft"``.

        Rigid: no obliquity factor (the Rayleigh integral of a rigidly baffled piston).
        Soft (pressure-release, Field II ``xdc_baffle(Th, 1)``): each patch is weighted by
        ``cosθ`` between its normal and the direction to the field point, so the response
        falls off at large angles. Applies on transmit and, by reciprocity, on receive.
        Every SIR method models it except the pedagogic `ReceptionPaired`.

        Returns
        -------
        str
            ``"rigid"`` or ``"soft"``.
        """
        return self._baffle

    @baffle.setter
    def baffle(self, value: str) -> None:
        """Set the baffle model.

        Parameters
        ----------
        value : str
            ``"rigid"`` or ``"soft"``.

        Raises
        ------
        ValueError
            If ``value`` is neither.
        """
        if value not in ("rigid", "soft"):
            raise ValueError(f"baffle must be 'rigid' or 'soft', got {value!r}.")
        self._baffle = value

    @property
    def excitation(self) -> Optional[np.ndarray]:
        """Excitation pulse for this transducer.

        1-D float32 array sampled at the simulation sampling frequency.
        None = impulse (delta) excitation.

        Returns
        -------
        ndarray or None
            Excitation array of shape ``(L_exc,)``, or None.
        """
        return self._excitation

    @excitation.setter
    def excitation(self, value: Optional[np.ndarray]) -> None:
        """Set excitation pulse; converts to 1-D float32 or stores None.

        Parameters
        ----------
        value : ndarray or None
            Excitation pulse to store. Converted to float32 and ravelled.
        """
        if value is not None:
            value = np.asarray(value, dtype=np.float32).ravel()
        self._excitation = value

    # ------------------------------------------------------------------
    # Abstract methods — must be implemented by every subclass
    # ------------------------------------------------------------------

    @abstractmethod
    def _compute_element_centers(self) -> np.ndarray:
        """Return element centre positions, shape ``(n_elements, 3)`` in metres."""

    @abstractmethod
    def _build_subdivisions(
        self,
    ) -> Tuple[List[np.ndarray], float, List[int]]:
        """
        Build rectangular sub-patches for the entire aperture.

        Returns
        -------
        sub_quad_verts : list of ndarray (4, 3)
        sub_area : float
        sub_el_idx : list of int
        """

    # ------------------------------------------------------------------
    # Shared methods — provided by the base class
    # ------------------------------------------------------------------

    def compute_delays(
        self,
        focus_mm=None,
        *,
        angle_steering_deg=None,
        c: Optional[float] = None,
        inplace: bool = True,
        plot: bool = False,
    ) -> np.ndarray:
        """
        Compute per-element time delays for electronic focusing or plane-wave steering.

        Exactly one of ``focus_mm`` or ``angle_steering_deg`` must be provided.

        Parameters
        ----------
        focus_mm : array-like, shape (2,) or (3,), optional
            Focal point in mm. If 2-D ``[x, z]``, y=0 is assumed.
            Mutually exclusive with ``angle_steering_deg``.
        angle_steering_deg : float or (float, float), optional
            Plane-wave steering angle(s) in degrees.
            A single float steers in the xz-plane only: ``(θ_x, θ_y=0)``.
            A tuple ``(θ_x, θ_y)`` steers in both xz and yz planes (matrix or
            3-D arrays). The angles are in the array's own frame: after
            `transform` or `aim` the wave steers along the moved array's axes.
            Mutually exclusive with ``focus_mm``.
        c : float, optional
            Speed of sound in m/s. Defaults to the transducer's `c` (1540).
        inplace : bool
            If True (default) store result in ``self.delays``.
        plot : bool
            If True, display a delay plot after computation.

        Returns
        -------
        ndarray
            Delays in seconds, shape ``(n_elements,)`` (minimum delay is always 0).

        Raises
        ------
        ValueError
            If both or neither of ``focus_mm`` / ``angle_steering_deg`` are given,
            or if the steering angles exceed the physical limit
            ``sin²θ_x + sin²θ_y > 1``.
        """
        if self.n_elements == 1:
            warnings.warn(
                f"{self.name} is a mono-element transducer. "
                "compute_delays() is ignored — the entire aperture surface "
                "acts simultaneously, so element-level delays do not apply.",
                UserWarning,
                stacklevel=2,
            )
            return np.zeros(1)

        if focus_mm is not None and angle_steering_deg is not None:
            raise ValueError("Specify focus_mm or angle_steering_deg, not both.")
        if focus_mm is None and angle_steering_deg is None:
            raise ValueError("One of focus_mm or angle_steering_deg must be provided.")

        c = validators.validate_speed_of_sound(c) if c is not None else self.c

        if focus_mm is not None:
            focus_m = validators.validate_focus_coordinates(focus_mm)
            dist = np.linalg.norm(self.element_centers - focus_m, axis=1)
            if self.to_local(focus_m)[2] <= 0:  # Behind the face, in its own frame.
                # Diverging wave: earliest element fires first
                delays = dist - dist.min()
            else:
                # Focusing: farthest element fires first
                delays = dist.max() - dist
            delays /= c
        else:
            # Plane-wave steering
            if isinstance(angle_steering_deg, (int, float)):
                theta_x_deg, theta_y_deg = float(angle_steering_deg), 0.0
            else:
                theta_x_deg, theta_y_deg = (
                    float(angle_steering_deg[0]),  # ty: ignore[not-subscriptable]
                    float(angle_steering_deg[1]),  # ty: ignore[not-subscriptable]
                )

            theta_x = np.deg2rad(theta_x_deg)
            theta_y = np.deg2rad(theta_y_deg)
            sin_x, sin_y = np.sin(theta_x), np.sin(theta_y)
            nz_sq = 1.0 - sin_x**2 - sin_y**2
            if nz_sq < 0:
                raise ValueError(
                    f"Steering angles ({theta_x_deg:.1f}°, {theta_y_deg:.1f}°) exceed "
                    f"physical limit (sin²θ_x + sin²θ_y must be ≤ 1)."
                )
            # Unit steering direction in the array's own frame (θ_x along its
            # element axis, θ_y across it), rotated with the array: a probe
            # moved by `transform`/`aim` (e.g. RCA rows, turned 90° about z)
            # steers along its own axes, not along the global x.
            rotation = self.transform_matrix[:3, :3]
            n_vec = rotation @ np.array([sin_x, sin_y, np.sqrt(nz_sq)])
            # Signed projection of each element centre onto steering direction
            d_proj = self.element_centers @ n_vec  # (E,)
            # Element with min projection fires first (zero delay); others compensate.
            delays = (d_proj - d_proj.min()) / c  # (E,) non-negative

        if inplace:
            self.delays = delays
        if plot:
            self.plot_delays(delays)
        return delays

    def compute_apodization(
        self,
        focus_mm=None,
        *,
        FoverD: Optional[float] = None,
        apodization_type: Optional[str] = None,
        plot: bool = False,
        inplace: bool = True,
    ) -> np.ndarray:
        """
        Return uniform full-aperture apodization (all ones).

        Mono-element transducers use the full aperture by definition.
        Multi-element subclasses (linear, matrix) override this method with
        window-based aperture selection.

        Parameters
        ----------
        focus_mm : array-like, optional
            Accepted for API consistency with multi-element subclasses.
        FoverD : float, optional
            Accepted for API consistency.
        apodization_type : str, optional
            Accepted for API consistency.
        plot : bool
            Accepted for API consistency.
        inplace : bool
            If True (default), store result in ``self.apodization``.

        Returns
        -------
        ndarray
            Uniform apodization weights, shape ``(n_elements,)``.
        """
        if self.n_elements == 1:
            warnings.warn(
                f"{self.name} is a mono-element transducer. "
                "compute_apodization() returns uniform weights.",
                UserWarning,
                stacklevel=2,
            )

        apod = np.ones(self.n_elements, dtype=float)
        if inplace:
            self.apodization = apod
            self.apodization_type = "full"
        if plot:
            self.plot_apodization()
        return apod

    def set_apodization(self, weights: np.ndarray) -> None:
        """Set per-element apodization weights directly.

        Parameters
        ----------
        weights : ndarray
            Apodization weights, shape ``(n_elements,)``.
        """
        self.apodization = np.asarray(weights, dtype=float)

    def set_delays(self, delays: np.ndarray) -> None:
        """Set per-element delays directly (normalised so minimum = 0).

        Parameters
        ----------
        delays : ndarray
            Delays in seconds, shape ``(n_elements,)``.
        """
        d = np.atleast_1d(delays).astype(float)
        self.delays = d - d.min()

    def set_impulse_response(self, ir: Optional[np.ndarray]) -> None:
        """Set the transducers impulse response.

        Parameters
        ----------
        ir : ndarray or None
            Impulse response array. Converted to 1-D float32 and ravelled.
            None = ideal (delta) response.
        """
        self.impulse_response = ir

    def set_excitation(self, exc: Optional[np.ndarray]) -> None:
        """Set the transducers excitation pulse.

        Parameters
        ----------
        exc : ndarray or None
            Excitation array. Converted to 1-D float32 and ravelled.
            None = impulse (delta) excitation.
        """
        self.excitation = exc

    def get_mesh(self) -> pv.PolyData:
        """
        Build a PyVista surface mesh of the transducer.

        Returns
        -------
        pyvista.PolyData
            Mesh with ``'Apodization'`` and ``'Delays'`` as cell arrays.
        """
        return geometry_utils.create_mesh_from_quads(
            self.sub_quad_verts,
            self.sub_el_idx,
            self.apodization,
            self.delays,
            scale_to_mm=True,
        )

    def show(
        self,
        *,
        window_size: Tuple[int, int] = (800, 600),
        scalars: str = "Apodization",
        notebook: Optional[bool] = None,
        jupyter_backend: Optional[str] = None,
        colorbar_title: Optional[str] = None,
        **kwargs,
    ) -> None:
        """
        Interactive 3-D visualisation of the transducer surface.

        Parameters
        ----------
        window_size : (int, int)
            Pixel dimensions of the render window.
        scalars : {'Apodization', 'Delays'}
            Which cell array to colour by.
        notebook : bool, optional
            Render inside a Jupyter notebook. Default None: auto-detect (inline in
            Jupyter, a desktop window elsewhere).
        jupyter_backend : str, optional
            Backend string passed to PyVista (``'static'``, ``'trame'`` …).
        colorbar_title : str, optional
            Override the default colour-bar label.
        **kwargs
            Forwarded to ``plotter.add_mesh()``.
        """
        plotter = pv.Plotter(window_size=window_size, notebook=notebook)
        self.add_to_plotter(
            plotter, scalars=scalars, colorbar_title=colorbar_title, **kwargs
        )
        _finish_plotter(plotter, jupyter_backend)

    def add_to_plotter(
        self,
        plotter: pv.Plotter,
        *,
        scalars: str = "Apodization",
        colorbar_title: Optional[str] = None,
        shift_mm: Optional[np.ndarray] = None,
        **kwargs,
    ) -> None:
        """
        Add the transducer surface, coloured by apodization or delays, to a scene.

        Use it to compose several probes (or a probe and a field) in one PyVista
        window; `show` is this plus a fresh plotter, axes and grid.

        Parameters
        ----------
        plotter : pyvista.Plotter
            Scene to draw into.
        scalars : {'Apodization', 'Delays'}
            Which cell array to colour by.
        colorbar_title : str, optional
            Override the default colour-bar label.
        shift_mm : (3,) array-like, optional
            Translation (mm) applied to the drawn mesh only, to pull apart surfaces
            that overlap in space. The transducer geometry, and hence every
            simulation, is untouched.
        **kwargs
            Forwarded to ``plotter.add_mesh()``; override the defaults below.
        """
        if scalars not in ("Apodization", "Delays"):
            raise ValueError(
                f"scalars must be 'Apodization' or 'Delays', got '{scalars}'"
            )

        mesh = self.get_mesh()
        if shift_mm is not None:
            mesh = mesh.translate(np.asarray(shift_mm, dtype=float), inplace=False)

        if scalars == "Apodization":
            cmap, title, clim = "cool", "Apodization", [0, 1]
        else:
            cmap, title, clim = "rainbow", "Delays (s)", None

        if colorbar_title is not None:
            title = colorbar_title

        defaults = {
            "scalars": scalars,
            "cmap": cmap,
            "clim": clim,
            "show_scalar_bar": True,
            "scalar_bar_args": {
                "title": title,
                "vertical": True,
                "position_x": 0.8,
                "position_y": 0.1,
            },
            "opacity": 1.0,
            "show_edges": True,
            "ambient": 1,
        }
        if "color" in kwargs:
            # A solid colour replaces the scalar colouring; PyVista would ignore it
            # while `scalars` is set.
            for key in (
                "scalars",
                "cmap",
                "clim",
                "show_scalar_bar",
                "scalar_bar_args",
            ):
                defaults.pop(key)
                kwargs.pop(key, None)
        for key, val in defaults.items():
            kwargs.setdefault(key, val)

        plotter.add_mesh(mesh, **kwargs)

    def plot_apodization(
        self,
        apodization: Optional[np.ndarray] = None,
        *,
        figsize: Tuple[int, int] = (6, 5),
        ax=None,
    ):
        """Plot apodization weights as a line/stem chart.

        For 2-D matrix transducers, override this method to produce an image.

        Parameters
        ----------
        apodization : ndarray, optional
            Weights to plot. Defaults to ``self.apodization``.
        figsize : tuple of int
            Figure size in inches ``(width, height)``.
        ax : matplotlib.axes.Axes, optional
            Axes to draw on. If *None*, a new figure is created.

        Returns
        -------
        matplotlib.axes.Axes or None
            The axes object if ``ax`` was provided, otherwise *None*.
        """
        standalone = ax is None
        if apodization is None:
            apodization = self.apodization
        if standalone:
            _, ax = plt.subplots(figsize=figsize)

        assert ax is not None
        ax.plot(
            np.arange(self.n_elements),
            apodization,
            "k-",
            marker="o",
            markerfacecolor="r",
        )
        ax.set_title(f"Apodization: {self.apodization_type}")
        ax.set_xlabel("Element #")
        ax.set_ylabel("Weight")
        ax.grid(True)

        if standalone:
            plt.tight_layout()
            plt.show()
            plt.close()
        else:
            return ax

    def plot_delays(
        self,
        delays: Optional[np.ndarray] = None,
        *,
        figsize: Tuple[int, int] = (6, 5),
        ax=None,
    ):
        """Plot per-element delays in microseconds.

        Parameters
        ----------
        delays : ndarray, optional
            Delays to plot. Defaults to ``self.delays``.
        figsize : tuple of int
            Figure size in inches ``(width, height)``.
        ax : matplotlib.axes.Axes, optional
            Axes to draw on. If *None*, a new figure is created.

        Returns
        -------
        matplotlib.axes.Axes or None
            The axes object if ``ax`` was provided, otherwise *None*.
        """
        standalone = ax is None
        if delays is None:
            delays = self.delays
        if standalone:
            _, ax = plt.subplots(figsize=figsize)

        assert ax is not None
        ax.plot(
            np.arange(self.n_elements),
            delays * 1e6,
            "k-",
            marker="o",
            markerfacecolor="r",
        )
        ax.set_title("Delays")
        ax.set_xlabel("Element #")
        ax.set_ylabel("Delay (µs)")
        ax.grid(True)

        if standalone:
            plt.tight_layout()
            plt.show()
            plt.close()
        else:
            return ax

    def plot_delays_apodization(self, figsize: Tuple[int, int] = (10, 4)) -> None:
        """Side-by-side delay and apodization plot.

        Parameters
        ----------
        figsize : tuple of int
            Figure size in inches ``(width, height)``.
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        self.plot_delays(ax=ax1)
        self.plot_apodization(ax=ax2)
        plt.tight_layout()
        plt.show()
        plt.close()

    def transform(self, T_matrix) -> None:
        """Rigidly move the aperture in space (rotation then translation).

        Applies the homogeneous transform to the computed geometry — patch
        vertices, patch frames (centres, normals, tangents) and element
        centres — so the SIR simulation and the visualisation both see the
        moved aperture. Patch widths are rotation-invariant and unchanged.

        Delays and apodization are firing-time / weight state, not geometry,
        so they are untouched: a focus computed *before* the move still aims
        at the old global-frame target — call ``compute_delays`` /
        ``compute_apodization`` again after moving if the beam must follow.

        Parameters
        ----------
        T_matrix : (4, 4) array-like
            Homogeneous rigid-body transform. The upper-left 3×3 block is the
            rotation (orthogonal, det +1); the last column is the translation
            **in mm** (user-facing unit).

        Raises
        ------
        ValueError
            If ``T_matrix`` is not ``(4, 4)`` or its 3×3 block is not a proper
            rotation — scaling or reflection would corrupt the patch widths
            and normals the SIR kernel relies on.

        Notes
        -----
        Simulators snapshot the transducer geometry at construction: after
        transforming, refresh them with ``sim.set("transducer", tx)``
        (Emission) or ``sim.set("tx", tx)`` / ``sim.set("rx", rx)``
        (Reception). ``clean()`` discards cached geometry, so a rebuilt
        transducer returns to its canonical pose (the transform is not
        replayed).
        """
        T = np.asarray(T_matrix, dtype=np.float64)
        if T.shape != (4, 4):
            raise ValueError(f"T_matrix must be a (4, 4) matrix, got {T.shape}.")
        R = T[:3, :3]
        t_m = T[:3, 3] * 1e-3  # translation column is in mm
        if not np.allclose(R @ R.T, np.eye(3), atol=1e-8) or not np.isclose(
            np.linalg.det(R), 1.0, atol=1e-8
        ):
            raise ValueError(
                "T_matrix rotation block must be a proper rotation "
                "(orthogonal, det = +1)."
            )

        # Build all lazy geometry in the canonical pose first, then move it.
        _ = self.element_centers
        _ = self.sub_quad_verts
        frames = self.sub_patch_frames

        assert self._element_centers is not None and self._sub_quad_verts is not None
        # Steering angles, "in front of" and lateral focus offsets are read in the
        # array's own frame (`to_local`), so keep the accumulated transform.
        self.transform_matrix = T @ self.transform_matrix
        self._element_centers = self._element_centers @ R.T + t_m
        self._sub_quad_verts = [q @ R.T + t_m for q in self._sub_quad_verts]
        frames["centers"] = np.asarray(frames["centers"], dtype=np.float64) @ R.T + t_m
        # Direction vectors rotate only (no translation).
        for key in ("normals", "tangents_u", "tangents_v"):
            frames[key] = np.asarray(frames[key], dtype=np.float64) @ R.T
        # Curved-surface frames carry the vertex list too; keep it the same object.
        if "corners" in frames:
            frames["corners"] = self._sub_quad_verts

    def to_local(self, points_m) -> np.ndarray:
        """World points (m) in the array's own frame: face at z = 0, beam along +z.

        `transform` and `aim` move the array; a focus or a pixel keeps its world
        position, but "in front of the array" and "lateral offset from its centre"
        are questions asked in the array's own frame. For an array never moved, the
        two frames are the same.

        Parameters
        ----------
        points_m : (..., 3) array-like
            Positions in world coordinates (m).

        Returns
        -------
        numpy.ndarray
            The same positions in the array's frame (m), same shape.
        """
        R, t_m = self.transform_matrix[:3, :3], self.transform_matrix[:3, 3] * 1e-3
        return (np.asarray(points_m, dtype=np.float64) - t_m) @ R

    @property
    def beam_axis(self) -> np.ndarray:
        """Direction the array faces: its own +z axis in world coordinates, ``(3,)``.

        Every eSDIva transducer is built facing +z (a flat array's normal, the middle
        of a convex arc, a cap's axis); `transform` and `aim` turn it. "In front of"
        and "behind" the array (a focus versus a diverging source, for example) are
        judged along this axis. It is the pose, not an average of the element
        normals, so a sparse or partly active aperture does not tilt it.

        Returns
        -------
        numpy.ndarray
            Unit vector, shape ``(3,)``; ``[0, 0, 1]`` for an array never moved.
        """
        return self.transform_matrix[:3, 2].copy()

    def aim(self, position_mm, target_mm, roll_deg: float = 0.0) -> None:
        """Place the aperture at `position_mm` with its beam axis pointing at `target_mm`.

        The canonical aperture faces +z from the origin. `aim` first turns it by
        `roll_deg` about its own beam axis (e.g. 90° lays a linear array's
        elements along y instead of x), then tilts +z onto the direction
        `target_mm - position_mm` by the smallest rotation, then moves it to
        `position_mm`. It is a `transform`, so it composes with the current
        pose; apply it to a canonical aperture, then recompute any focus.

        Parameters
        ----------
        position_mm : (3,) array-like
            Where the aperture centre goes, in mm.
        target_mm : (3,) array-like
            Point the beam axis must pass through, in mm.
        roll_deg : float, default: 0.0
            Rotation about the beam axis applied first, in degrees.
        """
        position = np.asarray(position_mm, dtype=float)
        a = np.deg2rad(roll_deg)
        roll = np.array(
            [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
        )
        T = np.eye(4)
        T[:3, :3] = (
            geometry_utils.rotation_matrix_z_to_normal(
                np.asarray(target_mm, dtype=float) - position
            )
            @ roll
        )
        T[:3, 3] = position
        self.transform(T)

    def clean(self) -> None:
        """Release cached geometry arrays to free memory."""
        self._element_centers = None
        self._sub_quad_verts = None
        self._sub_area = None
        self._sub_el_idx = None
        self._sub_patch_frames = None
        self.transform_matrix = np.eye(4)  # The rebuilt geometry is back at rest.
        print(f"{self.name} cleaned up.")

    def copy(self) -> "TransducerBase":
        """Return a deep copy of this transducer, including all state and cached geometry.

        Returns
        -------
        TransducerBase
            Independent copy: mutating its delays/apodization/geometry leaves
            the original untouched.
        """
        return copy.deepcopy(self)

    def get_state_dict(self) -> Dict[str, Any]:
        """Return a snapshot of the current apodization / delay state.

        Returns
        -------
        dict
            Keys ``apodization``, ``delays``, ``apodization_type``, ``FoverD``.
        """
        return {
            "apodization": self.apodization.copy(),
            "delays": self.delays.copy(),
            "apodization_type": self.apodization_type,
            "FoverD": self.FoverD,
        }

    def set_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore apodization / delay state from a dictionary.

        Parameters
        ----------
        state : dict
            State dictionary as returned by ``get_state_dict()``.
        """
        if "apodization" in state:
            self.apodization = state["apodization"]
        if "delays" in state:
            self.delays = state["delays"]
        if "apodization_type" in state:
            self.apodization_type = state["apodization_type"]
        if "FoverD" in state:
            self.FoverD = state["FoverD"]

    def __repr__(self) -> str:
        return (
            f"{self.name}(n_elements={self.n_elements}, "
            f"type='{self.type}', fc={self.fc / 1e6:.2f} MHz)"
        )
