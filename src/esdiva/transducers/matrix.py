"""
2-D matrix array transducer.

A matrix array is a rectangular grid of N_x × N_y elements.  All elements
are square-ish rectangular patches arranged in a 2-D plane.  Electronic
focusing and steering in both lateral directions are controlled by
``compute_delays`` / ``compute_apodization``.
"""

from time import time as TIME
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import windows

from . import validators
from .base import TransducerBase


class MatrixArrayTransducer(TransducerBase):
    """
    2-D matrix (multi-row) array transducer.

    Parameters
    ----------
    n_elements_x : int
        Number of elements in the x-direction (lateral).
    n_elements_y : int
        Number of elements in the y-direction (elevation).
    element_width_mm : float or array-like of length n_elements_x
        Element width(s) in x, in mm.  A scalar applies the same width to
        every column; an array allows per-column width variation.
    element_height_mm : float or array-like of length n_elements_y
        Element height(s) in y, in mm.  Scalar or per-row array.
    kerf_x_mm : float
        Inter-element gap in x, in mm (≥ 0).
    kerf_y_mm : float
        Inter-element gap in y, in mm (≥ 0).
    no_sub_x : int
        Subdivisions per element in x (≥ 1).
    no_sub_y : int
        Subdivisions per element in y (≥ 1).
    frequency_Hz : float, optional
        Centre frequency in Hz.
    dir_angle_deg : float, optional
        Half-angle directivity cone used when computing the active aperture
        for a given F/D.  Default is 30°.
    element : TransducerBase, optional
        One single-element transducer copied onto every cell of the grid, e.g. a
        `RadialProfileTransducer` lens cap (any radial profile, such as one
        optimised for a directivity), an `ElevationProfileTransducer` (lens along
        y), a `FlatCircularTransducer` disc or a one-element `CustomTransducer`.
        Like every eSDIva transducer it is made of small rectangular patches, so
        its patch size sets the accuracy as usual. Options that weight patches
        along a row or a column assume the default flat cells and do not apply to
        a custom element. Its face must fit within one pitch
        (cell size plus kerf), so neighbours never overlap. It brings its own patches
        (`no_sub_x`/`no_sub_y` are then unused) and its lens: each element's wave
        starts from the copy's phase centre (`element_lens_centers`,
        `element_lens_delays`). ``None`` gives
        flat rectangular elements.
    """

    def __init__(
        self,
        *,
        n_elements_x: int,
        n_elements_y: int,
        element_width_mm,
        element_height_mm,
        kerf_x_mm: float,
        kerf_y_mm: float,
        no_sub_x: int = 1,
        no_sub_y: int = 1,
        frequency_Hz: Optional[float] = None,
        dir_angle_deg: float = 30.0,
        element: Optional[TransducerBase] = None,
    ) -> None:
        super().__init__()
        t0 = TIME()

        self.type = "matrix"
        self.name = "MatrixArrayTransducer"

        # --- expand scalar/array element sizes ---
        widths_mm = np.atleast_1d(np.asarray(element_width_mm, dtype=float))
        heights_mm = np.atleast_1d(np.asarray(element_height_mm, dtype=float))
        if widths_mm.size == 1:
            widths_mm = np.full(n_elements_x, widths_mm[0])
        if heights_mm.size == 1:
            heights_mm = np.full(n_elements_y, heights_mm[0])
        if len(widths_mm) != n_elements_x:
            raise ValueError(
                f"element_width_mm has {len(widths_mm)} values but n_elements_x={n_elements_x}."
            )
        if len(heights_mm) != n_elements_y:
            raise ValueError(
                f"element_height_mm has {len(heights_mm)} values but n_elements_y={n_elements_y}."
            )

        validators.validate_kerf(kerf_x_mm, widths_mm.min(), name="kerf_x_mm")
        validators.validate_kerf(kerf_y_mm, heights_mm.min(), name="kerf_y_mm")
        no_sub_x, no_sub_y = validators.validate_subdivisions(no_sub_x, no_sub_y)

        self.n_elem_x = n_elements_x
        self.n_elem_y = n_elements_y
        self.n_elements = n_elements_x * n_elements_y

        # Per-element size arrays (metres)
        self._widths_m = widths_mm * 1e-3  # shape (n_elements_x,)
        self._heights_m = heights_mm * 1e-3  # shape (n_elements_y,)

        # Representative scalars for eSDIva compatibility
        self.elem_width = float(self._widths_m.mean())
        self.elem_height = float(self._heights_m.mean())

        self.kerf_x = kerf_x_mm * 1e-3
        self.kerf_y = kerf_y_mm * 1e-3
        self.pitch_x = self.elem_width + self.kerf_x  # representative pitch
        self.pitch_y = self.elem_height + self.kerf_y
        self.no_sub_x = no_sub_x
        self.no_sub_y = no_sub_y
        self.dir_angle_deg = dir_angle_deg

        self.fc = float(frequency_Hz) if frequency_Hz is not None else 1e6
        if element is not None:
            if element.n_elements != 1:
                raise ValueError(
                    f"element must be a single-element transducer, got {element.n_elements}."
                )
            # Patch centres lie on the true face; the flat patches of a curved face
            # poke slightly past its rim, so their corners would overstate it.
            centres = element.to_local(np.asarray(element.sub_patch_frames["centers"]))
            half_w, half_h = np.abs(centres[:, :2]).max(axis=0)
            pitch_x = (self._widths_m.min() + self.kerf_x) / 2
            pitch_y = (self._heights_m.min() + self.kerf_y) / 2
            if half_w > pitch_x or half_h > pitch_y:
                raise ValueError(
                    f"element face {2e3 * half_w:.3f} x {2e3 * half_h:.3f} mm is wider "
                    f"than the {2e3 * pitch_x:.3f} x {2e3 * pitch_y:.3f} mm pitch: "
                    "neighbours would overlap."
                )
            element = element.copy()
        self.element = element

        n_patches = self.n_elements * (
            no_sub_x * no_sub_y if element is None else element.n_sub_patches
        )
        print(
            f"MatrixArrayTransducer initialised in {TIME() - t0:.4f} s  "
            f"({self.n_elements} elements, {n_patches} patches)."
        )

    # ------------------------------------------------------------------
    # Abstract method implementations
    # ------------------------------------------------------------------

    def _compute_element_centers(self) -> np.ndarray:
        """Rectangular grid of element centres in the z=0 plane.

        Handles non-uniform element sizes by accumulating widths/heights.
        """
        # x positions: cumulative sum of widths + kerfs, centred at 0
        total_w = self._widths_m.sum() + (self.n_elem_x - 1) * self.kerf_x
        x_edges = np.concatenate([[0.0], np.cumsum(self._widths_m[:-1] + self.kerf_x)])
        x_centers = x_edges + self._widths_m / 2 - total_w / 2

        # y positions
        total_h = self._heights_m.sum() + (self.n_elem_y - 1) * self.kerf_y
        y_edges = np.concatenate([[0.0], np.cumsum(self._heights_m[:-1] + self.kerf_y)])
        y_centers = y_edges + self._heights_m / 2 - total_h / 2

        centers = []
        for y in y_centers:
            for x in x_centers:
                centers.append([x, y, 0.0])
        return np.array(centers)

    def _build_patch_frames(self):
        if self.element is None:
            return super()._build_patch_frames()
        # The element's patch frames in its own rest frame (face at z = 0), tiled.
        el = self.element
        R = getattr(el, "_pose_R", np.eye(3))
        f = el.sub_patch_frames
        one = {
            k: np.asarray(f[k], np.float64) @ R
            for k in ("normals", "tangents_u", "tangents_v")
        }
        one["centers"] = el.to_local(f["centers"])
        one["wu"], one["wv"] = np.asarray(f["wu"]), np.asarray(f["wv"])
        n = self.n_elements
        frames = {
            k: np.tile(v, (n, 1)) if v.ndim == 2 else np.tile(v, n)
            for k, v in one.items()
        }
        frames["centers"] = frames["centers"] + np.repeat(
            self.element_centers, len(one["wu"]), axis=0
        )
        return frames

    @property
    def element_lens_centers(self) -> np.ndarray:
        """Each cell's wave origin: the `element` copy's phase centre, ``(n_elements, 3)`` m.

        The element's lens center sits a fixed distance along its axis; every cell
        keeps that distance along its own normal. Flat cells: `element_centers`.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(n_elements, 3)``; follows `transform` and `aim`.
        """
        if self.element is None:
            return self.element_centers
        el = self.element
        offset = (el.element_lens_centers - el.element_centers) @ el.element_normals[0]
        return self.element_centers + offset[0] * self.element_normals

    @property
    def element_lens_delays(self) -> np.ndarray:
        """Time each cell's wave passes its lens center: the `element`'s, ``(n_elements,)`` s.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(n_elements,)``; zeros for flat cells.
        """
        if self.element is None:
            return np.zeros(self.n_elements)
        return np.full(self.n_elements, self.element.element_lens_delays[0])

    def _default_elevation_lens_sag(self) -> float:
        return 0.0 if self.element is None else float(self.element.elevation_lens_sag)

    def _build_subdivisions(
        self,
    ) -> Tuple[List[np.ndarray], float, List[int]]:
        """Patches tiling every element: flat rectangles, or copies of `element`.

        Each element uses its own width/height so variable-size arrays are
        supported.  The representative patch area returned is the mean area.
        """
        if self.element is not None:
            local = [self.element.to_local(q) for q in self.element.sub_quad_verts]
            quads = [q + c for c in self.element_centers for q in local]
            el_indices = np.repeat(np.arange(self.n_elements), len(local)).tolist()
            return quads, float(self.element.sub_area), el_indices
        quads, el_indices = [], []
        total_area = 0.0

        for iy in range(self.n_elem_y):
            h = self._heights_m[iy]
            ys_local = np.linspace(-h / 2, h / 2, self.no_sub_y + 1)
            for ix in range(self.n_elem_x):
                w = self._widths_m[ix]
                xs_local = np.linspace(-w / 2, w / 2, self.no_sub_x + 1)
                patch_area = (w / self.no_sub_x) * (h / self.no_sub_y)
                total_area += patch_area * self.no_sub_x * self.no_sub_y

                idx = iy * self.n_elem_x + ix
                center = self.element_centers[idx]
                for i in range(self.no_sub_x):
                    for j in range(self.no_sub_y):
                        corners = (
                            np.array(
                                [
                                    [xs_local[i], ys_local[j], 0.0],
                                    [xs_local[i + 1], ys_local[j], 0.0],
                                    [xs_local[i + 1], ys_local[j + 1], 0.0],
                                    [xs_local[i], ys_local[j + 1], 0.0],
                                ]
                            )
                            + center
                        )
                        quads.append(corners)
                        el_indices.append(idx)

        mean_area = total_area / len(quads) if quads else 0.0
        return quads, mean_area, el_indices

    # ------------------------------------------------------------------
    # 2-D apodization — override with windowed aperture selection
    # ------------------------------------------------------------------

    def compute_apodization(
        self,
        focus_mm=None,
        *,
        FoverD: Optional[float] = None,
        apodization_type: Optional[str] = "circular",
        plot: bool = False,
        inplace: bool = True,
    ) -> np.ndarray:
        """
        Compute per-element 2-D apodization for focusing at ``focus_mm``.

        The active aperture diameter is computed from the directivity angle and
        F/D ratio.  Supported window shapes are circular (elliptical mask),
        rectangular, Hanning, and Hamming.

        **Aperture convention (frozen — validated against an external
        simulator; do not change without re-validating).** The active aperture
        diameter is the directivity-cone footprint at the focal depth scaled by
        the F-number, ``d = 2·|z_foc|·tan(dir_angle_deg)/(F/D)``, applied to
        BOTH axes (square active aperture), and the window centre steps by the
        element size (``round(focus/elem_size)``). Note this differs from the
        1-D arrays' convention (``D = |z_foc|/(F/D)``, centring by pitch): at
        the default ``dir_angle_deg = 30°`` this aperture is ``2·tan 30° ≈
        1.15×`` wider than ``|z|/F#``.

        Parameters
        ----------
        focus_mm : array-like, shape (3,)
            Focal point ``[x, y, z]`` in mm.  Must be 3-D.
        FoverD : float, optional
            F-number.
        apodization_type : {'none', 'rect', 'circular', 'hanning', 'hamming'}
            Window shape.  Default is ``'circular'``.
        plot : bool
            Display the 2-D apodization map after computation.
        inplace : bool
            Store result in ``self.apodization`` (default True).

        Returns
        -------
        ndarray
            Apodization weights, shape ``(n_elements,)``, flattened in
            row-major order (y-first).
        """
        if focus_mm is None:
            raise ValueError("focus_mm is required for multi-element transducers.")

        allowed = {"none", "rect", "circular", "hanning", "hamming"}
        if apodization_type not in allowed:
            raise ValueError(f"apodization_type must be one of {allowed}.")

        focus_m = np.array(focus_mm, dtype=float) * 1e-3
        if focus_m.shape != (3,):
            raise ValueError("focus_mm must be a 3-D coordinate [x, y, z].")

        x_foc, y_foc, z_foc = self.to_local(focus_m)  # In the array's own frame.
        N_x, N_y = self.n_elem_x, self.n_elem_y

        if z_foc <= 0:
            print("z_foc <= 0: computing diverging-wave apodization.")

        if apodization_type == "none":
            apod_2d = np.ones((N_x, N_y))
        else:
            if FoverD is not None:
                self.FoverD = float(FoverD)
            if self.FoverD is None:
                print("F/D not set — defaulting to 1.0.")
                self.FoverD = 1.0

            # Active aperture diameter from directivity + F/D
            d_tx = 2 * abs(z_foc) * np.tan(np.radians(self.dir_angle_deg)) / self.FoverD
            Nvx = int(round(d_tx / self.pitch_x)) | 1  # force odd
            Nvy = int(round(d_tx / self.pitch_y)) | 1

            if apodization_type == "rect":
                profile = np.ones((Nvx, Nvy))
            elif apodization_type == "circular":
                Y, X = np.ogrid[:Nvx, :Nvy]
                cx, cy = (Nvx - 1) / 2, (Nvy - 1) / 2
                profile = (
                    (X - cx) ** 2 / (Nvx / 2) ** 2 + (Y - cy) ** 2 / (Nvy / 2) ** 2
                ) <= 1
                profile = profile.astype(float)
            elif apodization_type == "hanning":
                profile = np.outer(windows.hann(Nvx), windows.hann(Nvy))
            else:  # hamming
                profile = np.outer(windows.hamming(Nvx), windows.hamming(Nvy))

            sx = int(np.round(x_foc / self.elem_width))
            sy = int(np.round(y_foc / self.elem_height))
            # Clamp each window CENTRE to the physical aperture ([0, N_x-1] /
            # [0, N_y-1]): the profile centre (a_xc, a_yc) tracks the focus but
            # stops at the edge element when the focus steers past the aperture,
            # so a focus beyond the array gives a full edge sub-aperture butted
            # against the last row/column, not a sliver sliding off the array.
            cx = min(max(N_x // 2 + sx, 0), N_x - 1)
            cy = min(max(N_y // 2 + sy, 0), N_y - 1)
            ix = np.arange(Nvx) - (Nvx - 1) // 2 + cx
            iy = np.arange(Nvy) - (Nvy - 1) // 2 + cy
            valid_x = (ix >= 0) & (ix < N_x)
            valid_y = (iy >= 0) & (iy < N_y)

            apod_2d = np.zeros((N_x, N_y))
            apod_2d[np.ix_(ix[valid_x], iy[valid_y])] = profile[
                np.ix_(valid_x, valid_y)
            ]

        # Flatten in y-first (row-major) order to match element_centers ordering
        apod = apod_2d.T.flatten()

        if inplace:
            self.apodization = apod
            self.apodization_type = apodization_type
        if plot:
            self.plot_apodization(apod)
        return apod

    # ------------------------------------------------------------------
    # 2-D plot overrides
    # ------------------------------------------------------------------

    def plot_apodization(
        self,
        apodization: Optional[np.ndarray] = None,
        *,
        figsize: Tuple = (6, 5),
        ax=None,
        **kwargs,
    ):
        """Display the 2-D apodization map as an image.

        Parameters
        ----------
        apodization : ndarray, optional
            Weights to plot. Defaults to ``self.apodization``.
        figsize : tuple of int
            Figure size in inches ``(width, height)``.
        ax : matplotlib.axes.Axes, optional
            Axes to draw on. If *None*, a new figure is created.
        **kwargs
            Forwarded to ``ax.imshow()``.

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
        # Flat order is y-major (element e = iy·n_x + ix), so rows = y, cols = x.
        im = ax.imshow(
            apodization.reshape((self.n_elem_y, self.n_elem_x)),
            cmap="cool",
            vmin=0,
            vmax=1,
            **kwargs,
        )
        ax.set_title(f"Apodization: {self.apodization_type}")
        ax.set_xlabel("Element x #")
        ax.set_ylabel("Element y #")
        ax._im = im  # ty: ignore[invalid-assignment]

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
        figsize: Tuple = (6, 5),
        ax=None,
        **kwargs,
    ):
        """Display the 2-D delay map as an image.

        Parameters
        ----------
        delays : ndarray, optional
            Delays to plot. Defaults to ``self.delays``.
        figsize : tuple of int
            Figure size in inches ``(width, height)``.
        ax : matplotlib.axes.Axes, optional
            Axes to draw on. If *None*, a new figure is created.
        **kwargs
            Forwarded to ``ax.imshow()``.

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
        # Flat order is y-major (element e = iy·n_x + ix), so rows = y, cols = x.
        im = ax.imshow(
            delays.reshape((self.n_elem_y, self.n_elem_x)) * 1e6,
            cmap="jet",
            **kwargs,
        )
        ax.set_title("Delays (µs)")
        ax.set_xlabel("Element x #")
        ax.set_ylabel("Element y #")
        ax._im = im  # ty: ignore[invalid-assignment]
        if standalone:
            plt.tight_layout()
            plt.show()
            plt.close()
        else:
            return ax

    def __repr__(self) -> str:
        return (
            f"MatrixArrayTransducer("
            f"n_elem=({self.n_elem_x},{self.n_elem_y}), "
            f"elem_width={self.elem_width * 1e3:.3f} mm, "
            f"elem_height={self.elem_height * 1e3:.3f} mm, "
            f"kerf=({self.kerf_x * 1e3:.3f},{self.kerf_y * 1e3:.3f}) mm, "
            f"no_sub=({self.no_sub_x},{self.no_sub_y}), "
            f"fc={self.fc / 1e6:.2f} MHz)"
        )
