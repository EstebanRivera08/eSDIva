"""Row-column addressed (RCA) array: one matrix wired by columns and by rows."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyvista as pv

from .base import TransducerBase, _finish_plotter
from .linear import LinearArrayTransducer
from .matrix import MatrixArrayTransducer

ROT_Z_90 = np.array(
    [[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0, 0, 0, 1.0]]
)
"""4x4 rotation of +90° about z: turns the columns (bars along y) into the rows."""


class _TiedArray(LinearArrayTransducer):
    """One electrode set of an RCA: element i is line i of matrix crossings, wired
    together. A linear array in its own frame (elements along x), so delays and
    apodization work as for any `LinearArrayTransducer`."""

    def __init__(self, matrix: MatrixArrayTransducer, rows: bool) -> None:
        n = matrix.n_elem_x
        super().__init__(
            n_elements=n,
            element_width_mm=matrix.elem_width * 1e3,
            element_height_mm=(n * matrix.pitch_x - matrix.kerf_x) * 1e3,
            kerf_mm=matrix.kerf_x * 1e3,
            no_sub_x=1,
            no_sub_y=1,
            frequency_Hz=matrix.fc,
        )
        # Rows are built turned -90° about z (row j along x), then turned back by
        # the RCA, so both sets hold the very same crossings.
        R = ROT_Z_90[:3, :3].T if rows else np.eye(3)
        crossing = np.arange(matrix.n_elements)
        frames = matrix.sub_patch_frames
        # Canonical geometry, rebuilt from here after `clean()`.
        self._crossings = (
            [q @ R.T for q in matrix.sub_quad_verts],
            matrix.sub_area,
            list(
                (crossing // n if rows else crossing % n)[np.asarray(matrix.sub_el_idx)]
            ),
            {
                k: np.asarray(frames[k], np.float64) @ R.T
                for k in ("centers", "normals", "tangents_u", "tangents_v")
            }
            | {"wu": np.asarray(frames["wu"]), "wv": np.asarray(frames["wv"])},
        )
        # Every crossing has the same lens: its phase centre a fixed distance along
        # the normal, passed at a fixed delay. A bar's wave starts from that line.
        normal = matrix.element_normals[0]
        self._lens_offset = float(
            (matrix.element_lens_centers[0] - matrix.element_centers[0]) @ normal
        )
        self._lens_delay = float(matrix.element_lens_delays[0])
        self._sag = float(matrix.elevation_lens_sag)

    def _build_subdivisions(self) -> Tuple[List[np.ndarray], float, List[int]]:
        quads, area, idx, _ = self._crossings
        return [q.copy() for q in quads], area, list(idx)

    def _build_patch_frames(self) -> Dict:
        return {k: v.copy() for k, v in self._crossings[3].items()}

    def _default_elevation_lens_sag(self) -> float:
        return self._sag

    @property
    def element_lens_centers(self) -> np.ndarray:
        """Each bar's wave origin: its crossings' phase centres, on the bar's axis.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(n_elements, 3)`` in m; follows `transform`.
        """
        return self.element_centers + self._lens_offset * self.element_normals

    @property
    def element_lens_delays(self) -> np.ndarray:
        """Time each bar's wave passes its lens centers (its crossings'), in s.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(n_elements,)``.
        """
        return np.full(self.n_elements, self._lens_delay)


class RowColumnAddressedTransducer:
    """Row-column addressed (RCA) probe: an N×N matrix wired by columns and by rows.

    A fully populated N×N matrix needs N² channels. An RCA keeps 2N: each crossing
    of the matrix sits between a top electrode strip and a bottom one, at 90°. The
    N top strips ("columns", along y, steering in x) wire the crossings of each
    column together, the N bottom strips ("rows", along x, steering in y) those of
    each row. One set fires, typically the other listens, so each array focuses in
    one direction only. That is enough for 3-D imaging: plane waves or sound
    sheets swept along one array, received and beamformed on the other.

    The face is the matrix itself (`matrix`), so columns and rows share exactly the
    same crossings, kerfs and lens. A lens is a shaped crossing (`element`), e.g. a
    diverging `RadialProfileTransducer` cap on every crossing: each column then
    radiates from the line of its crossings' phase centres. Both sets are linear
    arrays to the simulators and the beamformer::

        rca = RowColumnAddressedTransducer(n_elements=64, element_width_mm=0.09,
                                           kerf_mm=0.01, frequency_Hz=15e6)
        p, coords = Emission(rca.columns)(grid)             # transmit on columns
        rf, coords = Reception(rca.columns, rca.rows)(...)  # receive on rows
        DAS(rf, coords, rca.columns, rca.rows, grid, events)

    Parameters
    ----------
    n_elements : int
        Columns and rows (N), the matrix is N×N.
    element_width_mm : float
        Crossing (and strip) width in mm; pitch = width + kerf.
    kerf_mm : float
        Gap between strips in mm.
    no_sub_x, no_sub_y : int, default: 1
        Patches across a flat crossing (unused with `element`, which brings its own).
    frequency_Hz : float, optional
        Centre frequency in Hz.
    element : TransducerBase, optional
        One single-element transducer copied onto every crossing (lens cap, disc,
        ...), as in `MatrixArrayTransducer`; it must fit one crossing.
    """

    def __init__(
        self,
        *,
        n_elements: int,
        element_width_mm: float,
        kerf_mm: float,
        no_sub_x: int = 1,
        no_sub_y: int = 1,
        frequency_Hz: Optional[float] = None,
        element: Optional[TransducerBase] = None,
    ) -> None:
        self.n_elements = n_elements
        self.pitch_mm = element_width_mm + kerf_mm
        self.bar_length_mm = n_elements * self.pitch_mm - kerf_mm
        self.matrix = MatrixArrayTransducer(
            n_elements_x=n_elements,
            n_elements_y=n_elements,
            element_width_mm=element_width_mm,
            element_height_mm=element_width_mm,
            kerf_x_mm=kerf_mm,
            kerf_y_mm=kerf_mm,
            no_sub_x=no_sub_x,
            no_sub_y=no_sub_y,
            frequency_Hz=frequency_Hz,
            element=element,
        )
        self.columns = _TiedArray(self.matrix, rows=False)
        self.rows = _TiedArray(self.matrix, rows=True)
        self.rows.transform(ROT_Z_90)
        self.columns.name, self.rows.name = "RCA columns", "RCA rows"
        self.fc = self.columns.fc

    def transform(self, T_matrix) -> None:
        """Rigidly move both arrays together (4x4, translation in mm).

        Parameters
        ----------
        T_matrix : (4, 4) array-like
            Homogeneous rigid-body transform, as for any transducer.
        """
        self.matrix.transform(T_matrix)
        self.columns.transform(T_matrix)
        self.rows.transform(T_matrix)

    def show(
        self,
        *,
        offset_mm: float = 0.1,
        window_size: Tuple[int, int] = (800, 600),
        scalars: str = "Apodization",
        notebook: Optional[bool] = None,
        jupyter_backend: Optional[str] = None,
        kwargs_columns: Optional[dict] = None,
        kwargs_rows: Optional[dict] = None,
    ) -> None:
        """Draw both arrays, each coloured by its own apodization or delays.

        Columns and rows share one physical face, so drawn in place they overlap
        and flicker. The rows are therefore drawn `offset_mm` behind the columns,
        along the face normal. **The offset is for display only**: the transducer
        geometry and every simulation keep both arrays on the same face.

        Parameters
        ----------
        offset_mm : float, default: 0.1
            Display-only gap (mm) between columns (front) and rows (behind).
            ``0`` draws them in their true, coincident position.
        window_size : (int, int)
            Pixel dimensions of the render window.
        scalars : {'Apodization', 'Delays'}
            Which cell array to colour both arrays by.
        notebook : bool, optional
            Render inside a Jupyter notebook. Default None: auto-detect (inline in
            Jupyter, a desktop window elsewhere).
        jupyter_backend : str, optional
            Backend string passed to PyVista (``'static'``, ``'trame'`` …).
        kwargs_columns, kwargs_rows : dict, optional
            Forwarded to ``plotter.add_mesh()`` for each array (e.g. ``cmap``,
            ``opacity``, ``color``); they override the defaults (columns ``cool`` /
            rows ``winter`` for apodization, ``gnuplot`` / ``rainbow`` for delays).
            ``color`` paints the array in one solid colour; its scalar bar is
            replaced by a legend entry (``label``, default: the array name).
        """
        plotter = pv.Plotter(window_size=window_size, notebook=notebook)
        title = "Apodization" if scalars == "Apodization" else "Delays (s)"
        # Mean patch normal = radiating direction of the face (follows transform/aim).
        normal = self.rows.sub_patch_frames["normals"].mean(axis=0)
        shift_mm = -offset_mm * normal / np.linalg.norm(normal)

        # Distinct colormaps tell the two bar sets apart at a glance.
        cmaps = {"Apodization": ("cool", "winter"), "Delays": ("gnuplot", "rainbow")}
        cmap_cols, cmap_rows = cmaps[scalars]
        needs_legend = False
        for array, shift, user_kwargs, x_bar, cmap in (
            (self.columns, None, kwargs_columns, 0.8, cmap_cols),
            (self.rows, shift_mm, kwargs_rows, 0.1, cmap_rows),
        ):
            # Distinct titles keep two scalar bars (PyVista merges same-titled bars).
            kwargs: dict[str, Any] = {
                "cmap": cmap,
                "scalar_bar_args": {
                    "title": f"{array.name} \n {title}",
                    "vertical": True,
                    "position_x": x_bar,
                    "position_y": 0.1,
                },
                **(user_kwargs or {}),
            }
            # Uniform values (e.g. the idle array's all-zero delays) carry no
            # information: paint them flat instead of a meaningless 0-1 bar.
            values = array.delays if scalars == "Delays" else array.apodization
            if np.ptp(values) == 0 and "color" not in kwargs:
                kwargs["color"] = "lightgray"
                kwargs["label"] = f"{array.name} (uniform {title.lower()})"
            # A solid colour has no scalar bar, so name it in a legend instead.
            if "color" in kwargs:
                kwargs.setdefault("label", array.name)
                needs_legend = True
            array.add_to_plotter(plotter, scalars=scalars, shift_mm=shift, **kwargs)

        if needs_legend:  # Some array was drawn in a solid colour.
            plotter.add_legend(
                bcolor="white", face="rectangle", size=(0.25, 0.1), loc="upper center"
            )

        if offset_mm:
            plotter.add_text(
                f"Rows drawn {offset_mm:g} mm behind columns (display only)",
                position="lower_edge",
                font_size=8,
            )
        _finish_plotter(plotter, jupyter_backend)

    def __repr__(self) -> str:
        return (
            f"RowColumnAddressedTransducer({self.n_elements}+{self.n_elements} bars, "
            f"pitch={self.pitch_mm:.3f} mm, bar_length={self.bar_length_mm:.2f} mm, "
            f"fc={self.fc / 1e6:.2f} MHz)"
        )
