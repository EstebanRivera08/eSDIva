"""Helper functions for spatial grids, time grids, and unit conversions."""

import time
import warnings

import numpy as np
from numba import njit, prange


def next_pow2(n):
    """Smallest power of two >= ``n`` (FFT length for linear convolution).

    Parameters
    ----------
    n : int
        Minimum required length.

    Returns
    -------
    int
        Smallest power of two greater than or equal to ``n``.
    """
    return 1 << (int(n - 1).bit_length())


def wrap_tqdm(iterable, **kwargs):
    """Wrap an iterable with a tqdm progress bar if tqdm is importable.

    Parameters
    ----------
    iterable : iterable
        The iterable to wrap.
    **kwargs
        Forwarded to ``tqdm`` (e.g. ``desc``, ``total``).

    Returns
    -------
    iterable
        The tqdm-wrapped iterable, or the original one when tqdm is not
        installed (progress display is optional, never required).
    """
    try:
        from tqdm import tqdm

        return tqdm(iterable, **kwargs)
    except ImportError:
        return iterable


def announce_eta(unit_s, n_units, label, threshold_s=5.0, n_done=1):
    """Print an estimated total run time for a long loop of identical units.

    Extrapolates ``unit_s × n_units`` and, when that projection exceeds
    ``threshold_s``, prints one line with the estimate and the expected finish
    clock time — confirmation that a long simulation was launched correctly
    and when to come back for it. Below the threshold nothing is printed.

    ``unit_s`` must come from a unit AFTER the first of the process: the first
    call of a numba kernel also pays its JIT compilation, which can be 50× the
    unit's real cost (a 4 s field once projected 1.9 min).

    Parameters
    ----------
    unit_s : float
        Wall time of one representative (post-warm-up) unit (seconds).
    n_units : int
        Total number of identical units in the loop.
    label : str
        What one unit is, for the message (e.g. ``"batches"``, ``"RX elements"``).
    threshold_s : float, default: 5.0
        Minimum projected total (seconds) before anything is printed.
    n_done : int, default: 1
        Units already completed, for the expected finish time.

    Returns
    -------
    bool
        True if the estimate was printed (the run is long).
    """
    est_s = unit_s * n_units
    if est_s <= threshold_s or n_units - n_done <= 0:
        return False
    finish = time.strftime(
        "%H:%M", time.localtime(time.time() + unit_s * (n_units - n_done))
    )
    est_val, unit = (est_s / 60, "min") if est_s >= 60 else (est_s, "s")
    # ASCII only: Windows consoles often decode cp1252, mangling dashes.
    msg = (
        f"  Estimated run time ~{est_val:.1f} {unit} "
        f"({n_units} {label}) - expect finish around {finish}"
    )
    # Route through tqdm.write when tqdm is present: a raw print() here lands in the
    # middle of an active progress bar's line, so tqdm reprints the bar on the next
    # update and the user sees it twice. tqdm.write clears the bar, writes the line
    # above it, and redraws — one bar, one estimate. Falls back to print without tqdm.
    try:
        from tqdm import tqdm

        tqdm.write(msg)
    except ImportError:
        print(msg, flush=True)
    return True


def eta_progress(iterable, n_total, *, label="batches", progress=True):
    """Yield from ``iterable``, announcing an ETA and tracking progress for long runs.

    The first iteration is a warm-up (it carries the numba JIT compilation) and is
    excluded from the rate; after the second, the per-unit time of the iterations
    since the first is extrapolated to ``n_total`` via
    [announce_eta][esdiva.utilities.helper_functions.announce_eta]; short runs
    (projected under 5 s) stay completely silent. For long runs, when
    ``progress`` is True a single carriage-return line keeps the iteration
    count, elapsed time, and remaining-time estimate updated (set it False when
    a tqdm bar already displays progress).

    Parameters
    ----------
    iterable : iterable
        The loop being timed; consumed one unit per iteration.
    n_total : int
        Total number of units ``iterable`` yields.
    label : str, default: "batches"
        What one unit is, for the printed messages.
    progress : bool, default: True
        Update an in-place progress line after the ETA announcement.

    Yields
    ------
    object
        The items of ``iterable``, unchanged.
    """
    t0 = time.perf_counter()
    t_first = 0.0
    long_run = False
    for i, item in enumerate(iterable):
        yield item
        elapsed = time.perf_counter() - t0
        if i == 0:
            t_first = elapsed  # warm-up unit: JIT compile, not representative
            continue
        unit_s = (elapsed - t_first) / i
        if i == 1:
            long_run = announce_eta(unit_s, n_total, label, n_done=2)
        if long_run and progress:
            remaining = unit_s * (n_total - i - 1)
            print(
                f"\r  {label} {i + 1}/{n_total} - "
                f"{elapsed:.0f}s elapsed, ~{remaining:.0f}s left ",
                end="",
                flush=True,
            )
    if long_run and progress:
        print()


def method_to_flag(method):
    """Map a SIR method name to the integer flag the kernel expects.

    ``"FST"`` → 0 (fully-sampled trapezoid: evaluate the continuous trapezoid SIR
    at every time sample), ``"sdi"`` → 1 (sparse delta integration: place only the 4
    corner deltas and double-integrate), ``"auto"``/``"temporal"`` → 2 (per-patch
    choice — SDI for wide trapezoids, FST for narrow ones, the best-of-both default
    for the time-domain path).

    Parameters
    ----------
    method : str
        SIR method name: ``"FST"``, ``"sdi"``, ``"auto"`` or ``"temporal"``.

    Returns
    -------
    int
        Kernel method flag (0, 1 or 2).
    """
    if method in ("FST", "fst"):
        return 0
    if method in ("sdi", "SDI"):
        return 1
    return 2  # auto (and "temporal": the per-patch SDI/FST choice)


# -------------------- Functions for pre calculations ---------------------------
@njit(parallel=True)
def compute_minmax_distance_patch_to_point(P, M, pts, center):
    """
    Compute the global min and max distance between field points and patch centres.

    Runs in parallel over field points via Numba's ``prange``.

    Parameters
    ----------
    P : int
        Number of field points.
    M : int
        Number of patches.
    pts : float32 array (P, 3)
        Field point coordinates (metres).
    center : float32 array (M, 3)
        Patch centre coordinates (metres).

    Returns
    -------
    global_max : float
        Maximum distance across all (point, patch) pairs (metres).
    global_min : float
        Minimum distance across all (point, patch) pairs (metres).
    """
    # Compute per-point min/max in parallel to avoid race conditions on shared scalars
    local_max = np.empty(P, dtype=np.float32)
    local_min = np.empty(P, dtype=np.float32)

    for p in prange(P):  # ty: ignore[not-iterable]
        # initialize per-point values
        max_d_p = 0.0
        min_d_p = 1e30
        for m in range(M):
            dx = pts[p, 0] - center[m, 0]
            dy = pts[p, 1] - center[m, 1]
            dz = pts[p, 2] - center[m, 2]

            dist_value = np.sqrt(dx * dx + dy * dy + dz * dz)
            if dist_value > max_d_p:
                max_d_p = dist_value
            if dist_value < min_d_p:
                min_d_p = dist_value

        local_max[p] = max_d_p
        local_min[p] = min_d_p

    # Reduce serially to get global min/max
    global_max = local_max[0]
    global_min = local_min[0]
    for p in range(1, P):
        if local_max[p] > global_max:
            global_max = local_max[p]
        if local_min[p] < global_min:
            global_min = local_min[p]

    return global_max, global_min


# ------------------ Functions for initialization -------------------------------
def compute_sub_elem_attributes(transducer):
    """
    Flatten transducer patch geometry into arrays required by the SIR kernel.

    Iterates over every patch using ``sub_quad_verts`` and ``sub_el_idx`` so
    that the patch-to-element mapping is correct even when the number of
    patches per element is not uniform (e.g. circular transducers).

    For curved transducers the vertices are flat rectangles in the local
    tangent plane (built by ``subdivide_cartesian``), so edge lengths
    give correct arc-length dimensions without any special treatment here.

    Parameters
    ----------
    transducer : TransducerBase
        Any configured transducer.  Must have ``sub_quad_verts``,
        ``sub_el_idx``, ``apodization``, and ``delays`` populated.

    Returns
    -------
    centers_sub_elem : float32 array (M, 3)
        Centroid of each patch (metres) — equals the surface point for patches
        built by ``subdivide_cartesian``.
    apodization_sub_elem : float32 array (M,)
        Weight of each patch: its element's `apodization` times its own
        `patch_apodization`.
    delays_sub_elem : float32 array (M,)
        Transmit delay (seconds) of the element that owns each patch.
    M : int
        Total number of patches.
    wx_arr : float32 array (M,)
        Width of each patch (metres) — ``‖v[1] - v[0]‖``.
    wy_arr : float32 array (M,)
        Height of each patch (metres) — ``‖v[3] - v[0]‖``.
    sub_el_idx_arr : int32 array (M,)
        Element index for each patch — maps patch m to parent element e.
    """
    centers_sub_elem, apodization_sub_elem, delays_sub_elem = [], [], []
    wx_list, wy_list, sub_el_idx_list = [], [], []
    # A patch's weight: its element's channel apodization times its own place on the
    # element face (all ones unless the transducer sets `patch_apodization`).
    patch_w = getattr(transducer, "patch_apodization", None)
    if patch_w is None:
        patch_w = np.ones(len(transducer.sub_el_idx))
    for m, (verts, el_idx) in enumerate(
        zip(transducer.sub_quad_verts, transducer.sub_el_idx)
    ):
        centers_sub_elem.append(verts.mean(axis=0))
        apodization_sub_elem.append(transducer.apodization[el_idx] * patch_w[m])
        delays_sub_elem.append(transducer.delays[el_idx])
        wx_list.append(np.linalg.norm(verts[1] - verts[0]))
        wy_list.append(np.linalg.norm(verts[3] - verts[0]))
        sub_el_idx_list.append(el_idx)

    centers_sub_elem = np.array(centers_sub_elem, dtype=np.float32)
    apodization_sub_elem = np.array(apodization_sub_elem, dtype=np.float32)
    delays_sub_elem = np.array(delays_sub_elem, dtype=np.float32)
    wx_arr = np.array(wx_list, dtype=np.float32)
    wy_arr = np.array(wy_list, dtype=np.float32)
    sub_el_idx_arr = np.array(sub_el_idx_list, dtype=np.int32)
    M = len(centers_sub_elem)
    return (
        centers_sub_elem,
        apodization_sub_elem,
        delays_sub_elem,
        M,
        wx_arr,
        wy_arr,
        sub_el_idx_arr,
    )


# ------------------ Functions to create spatial and temporal grid -----------------


# Spatial grid
def create_spatial_grid_from_dict(simulation_struct):
    """Create a simulation mesh for the ultrasound field.

    Parameters
    ----------
    simulation_struct : dict
        Dictionary containing the simulation parameters:
        - x_extent (or x_extent_mm) : list
            The extent of the simulation in the x direction (in mm).
        - y_extent (or y_extent_mm) : list
            The extent of the simulation in the y direction (in mm).
        - z_extent (or z_extent_mm) : list
            The extent of the simulation in the z direction (in mm).
        - dx (or dx_mm) : float
            The grid spacing in the x direction (in mm).
        - dy (or dy_mm) : float
            The grid spacing in the y direction (in mm).
        - dz (or dz_mm) : float
            The grid spacing in the z direction (in mm).

    Returns
    -------
    x : ndarray
        1-D array of x coordinates in mm.
    y : ndarray
        1-D array of y coordinates in mm.
    z : ndarray
        1-D array of z coordinates in mm.
    grid_points : ndarray
        Array of shape ``(N, 3)`` with all grid points in mm.

    Notes
    -----
    The point count per axis is forced **odd** so the grid always contains the
    extent midpoint — e.g. a symmetric ``x_extent`` keeps a sample exactly on
    the beam axis (x = 0), where the field peaks. Both endpoints are kept, so
    the actual spacing is ``(xf - x0) / (Nx - 1)`` and may differ slightly
    from the requested ``dx``; read the true axes from the returned
    ``x``/``y``/``z`` (also returned as ``coords`` by the simulators).
    """
    # Create a grid of points in the simulation space
    [x0, xf], [y0, yf], [z0, zf] = (
        simulation_struct["x_extent"],
        simulation_struct["y_extent"],
        simulation_struct["z_extent"],
    )
    dx, dy, dz = (
        simulation_struct["dx"],
        simulation_struct["dy"],
        simulation_struct["dz"],
    )

    Nx = int((xf - x0) / dx) if (dx != 0 and abs(xf - x0) > 1e-10) else 1
    Ny = int((yf - y0) / dy) if (dy != 0 and abs(yf - y0) > 1e-10) else 1
    Nz = int((zf - z0) / dz) if (dz != 0 and abs(zf - z0) > 1e-10) else 1
    if Nx % 2 == 0:
        Nx += 1
    if Ny % 2 == 0:
        Ny += 1
    if Nz % 2 == 0:
        Nz += 1

    x = np.linspace(x0, xf, Nx)
    y = np.linspace(y0, yf, Ny)
    z = np.linspace(z0, zf, Nz)
    # Create a meshgrid of points
    grid_points = np.array(np.meshgrid(x, y, z)).T.reshape(-1, 3)

    return x, y, z, grid_points


def create_3D_spatial_grid_from_points(field_points_mm):
    """Extract or build a 3-D coordinate grid from user-supplied field points.

    Accepts either a dict of grid parameters (delegated to
    ``create_spatial_grid_from_dict``) or a raw ``(N, 3)`` point array from
    which unique x, y, z axes are extracted.

    Parameters
    ----------
    field_points_mm : dict or ndarray
        Grid-parameter dict or ``(N, 3)`` point array in mm.

    Returns
    -------
    x : ndarray
        Unique x coordinates in mm.
    y : ndarray
        Unique y coordinates in mm.
    z : ndarray
        Unique z coordinates in mm.
    spatial_grid : ndarray
        Point array in metres, shape ``(N, 3)``.
    """
    field_points_mm = check_valid_field_points(field_points_mm)

    if isinstance(field_points_mm, dict):
        x, y, z, spatial_grid = create_spatial_grid_from_dict(field_points_mm)
    else:
        x = np.sort(np.unique(field_points_mm[:, 0]))
        y = np.sort(np.unique(field_points_mm[:, 1]))
        z = np.sort(np.unique(field_points_mm[:, 2]))

        if len(x) * len(y) * len(z) != field_points_mm.shape[0]:
            warnings.warn(
                f"unique(x)*unique(y)*unique(z) = {len(x)}x{len(y)}x{len(z)} differs from "
                f"the number of points provided (points.shape[0]={field_points_mm.shape[0]}). "
                "If you intended a grid, check the points or set `create_meshgrid=True` to "
                "recompute it.",
                UserWarning,
                stacklevel=2,
            )

        spatial_grid = np.array(np.meshgrid(x, y, z)).T.reshape(-1, 3)

    return x, y, z, spatial_grid * 1e-3  # convert to meters


def check_valid_field_points(field_points_mm):
    """Validate and normalise ``field_points_mm`` to a standard form.

    Accepts a grid-parameter dict (with ``x_extent``/``dx`` keys, or their
    ``_mm``-suffixed variants) or a numeric array/list of shape ``(N, 3)``
    or ``(3,)``.  Returns the input unchanged if it is already valid, or a
    normalised dict/array otherwise.  Raises ``ValueError`` on invalid input.

    Parameters
    ----------
    field_points_mm : dict or array-like
        Field points in mm as a dict, ndarray, list, or tuple.

    Returns
    -------
    dict or ndarray
        Validated field points.
    """
    if isinstance(field_points_mm, dict):
        # Detect which key convention is used
        if "x_extent" in field_points_mm:
            suffix = ""
        elif "x_extent_mm" in field_points_mm:
            suffix = "_mm"
        else:
            raise ValueError(
                "Dict must contain 'x_extent'/'y_extent'/'z_extent'/'dx'/'dy'/'dz' "
                "or their '_mm'-suffixed equivalents."
            )

        try:
            [x0, xf], [y0, yf], [z0, zf] = (
                field_points_mm[f"x_extent{suffix}"],
                field_points_mm[f"y_extent{suffix}"],
                field_points_mm[f"z_extent{suffix}"],
            )
            dx, dy, dz = (
                field_points_mm[f"dx{suffix}"],
                field_points_mm[f"dy{suffix}"],
                field_points_mm[f"dz{suffix}"],
            )
        except Exception as e:
            raise ValueError(
                f"Could not retrieve grid parameters from dict (suffix='{suffix}'): {e}"
            ) from e

        # Normalize to standard keys (no suffix) so downstream functions always work
        if suffix == "_mm":
            field_points_mm = {
                "x_extent": [x0, xf],
                "y_extent": [y0, yf],
                "z_extent": [z0, zf],
                "dx": dx,
                "dy": dy,
                "dz": dz,
            }

    elif isinstance(field_points_mm, (np.ndarray, list, tuple)):
        if isinstance(field_points_mm, (list, tuple)):
            field_points_mm = np.array(field_points_mm, dtype=np.float32)
        # check shape
        if field_points_mm.ndim < 2:
            if field_points_mm.shape[0] == 3:
                field_points_mm = field_points_mm.reshape(1, 3)
            else:
                raise ValueError("points must 1D (3,) or 2D (N,3).")
        elif field_points_mm.ndim == 2:
            pass
        else:
            raise ValueError("points must 1D (3,) or 2D (N,3).")

    else:
        raise ValueError("field_points_mm must be a dict or a numpy/list/tuple array.")

    return field_points_mm


def reshape_to_mapped_points(x, y, z, flattened_volume):
    """Reshape the flat SIR output to ``(Nt_or_1, Nx, Ny, Nz)`` layout.

    The SIR kernel returns a 2-D array ``(Nt, P)`` where ``P = Nx*Ny*Nz``
    field points were flattened with ``meshgrid`` order ``(z, x, y)`` (i.e.
    the loop order used during grid construction).  This function reverses
    that flattening and transposes the axes to the standard ``(Nt, Nx, Ny, Nz)``
    convention expected by the rest of the library.

    Parameters
    ----------
    x : ndarray
        1-D array of unique x coordinates.
    y : ndarray
        1-D array of unique y coordinates.
    z : ndarray
        1-D array of unique z coordinates.
    flattened_volume : ndarray or list
        Flat SIR output, shape ``(Nt, P)`` or ``(P,)``.

    Returns
    -------
    ndarray
        Reshaped array of shape ``(Nt, Nx, Ny, Nz)``.
    """
    if isinstance(flattened_volume, (list, tuple)):
        flattened_volume = np.array(flattened_volume)
    elif isinstance(flattened_volume, np.ndarray):
        pass
    else:
        raise ValueError("input must be a list or numpy array")

    if flattened_volume.ndim == 1:
        flattened_volume = flattened_volume.reshape(1, -1)

    return flattened_volume.reshape(
        flattened_volume.shape[0], len(z), len(x), len(y)
    ).transpose(0, 2, 3, 1)


def compute_time_grid(P, M, points, centers, wx, wy, c, fs, delays, verbose=True):
    """
    Compute the time axis needed to capture the full SIR response.

    The earliest possible arrival is ``(min_distance - 0.5*(wx+wy)) / c``
    and the latest is ``(max_distance + (wx+wy)) / c + max_delay``.  The
    returned grid spans this range at sampling interval ``1/fs``.

    Parameters
    ----------
    P, M : int
        Number of field points and patches.
    points : float32 (P, 3)
        Field point coordinates (metres).
    centers : float32 (M, 3)
        Patch centre coordinates (metres).
    wx, wy : float
        Patch dimensions (metres) — used to bound the SIR kernel width.
    c : float
        Speed of sound (m/s).
    fs : float
        Sampling frequency (Hz).
    delays : float32 (n_elements,)
        Per-element transmit delays (seconds).
    verbose : bool, optional
        Print diagnostic messages. Default True.

    Returns
    -------
    t_grid : ndarray
        Time samples in seconds, shape ``(T,)``.
    min_time : float
        Start of the time window (seconds).
    dt : float
        Sampling interval ``1/fs`` (seconds).
    T : int
        Number of time samples.
    """
    start = time.time()

    max_dist, min_dist = compute_minmax_distance_patch_to_point(P, M, points, centers)
    if verbose:
        print(
            f"Min distance: {min_dist * 1e3:.2f} mm, Max distance: {max_dist * 1e3:.2f} mm"
        )

    max_delay = delays.max()
    size_patch = wx + wy
    # Compute min and max time
    # t1 = min_l/c - 0.5*(max_Dt1 + max_Dt2) + min_delay
    # t4 = t1 + Dt1 + Dt2 = min_/c + 0.5*(max_Dt1 + max_Dt2) + max_delay
    # Dt1 and Dt2 max are wx/c and wy/c respectively
    # So:
    min_time = (min_dist - 0.5 * size_patch) / c  # us (or unit)
    max_time = (max_dist + size_patch) / c + max_delay  # us (or unit)

    dt = 1.0 / fs
    T = int(np.ceil((max_time - min_time) * fs))

    # Memory estimate for h_sir (P × T × 4 bytes float32). A genuine OOM risk is worth
    # a warning even when quiet; the milder INFO is verbose-only.
    h_sir_gb = P * T * 4 / 1e9
    if h_sir_gb >= 2.0:
        warnings.warn(
            f"grid Nx×Ny×Nz = {P:,} points and T={T} — estimated h_sir "
            f"~= {h_sir_gb:.1f} GB; this will likely cause a memory error. Reduce "
            "dx/dy/dz, shrink the extent, or compute a 2-D plane.",
            UserWarning,
            stacklevel=2,
        )
    elif h_sir_gb >= 0.5 and verbose:
        print(
            f"INFO: grid Nx×Ny×Nz = {P:,} points and T = {T} — "
            f"estimated h_sir ~= {h_sir_gb * 1e3:.0f} MB "
            "Consider a coarser grid if memory is limited.\n"
        )

    t_grid = min_time + np.arange(T, dtype=np.float32) * dt
    if verbose:
        print(
            f"Computed time grid from {min_time * 1e6:.2f} us to {max_time * 1e6:.2f} us, with {T} samples in {time.time() - start:.2f} seconds."
        )
    return t_grid, min_time, dt, T


def to_dB(matrix, *, vmin=None, vmax=None):
    """Convert a matrix to decibel (dB) scale.

    Parameters
    ----------
    matrix : array-like
        Input data (magnitude or complex).
    vmin : float, optional
        Floor value for the dB conversion (linear scale).
    vmax : float, optional
        Reference maximum for normalisation. Defaults to ``abs(matrix).max()``.

    Returns
    -------
    ndarray
        Values in decibels, normalised so that the peak is 0 dB.
    """

    mat = np.asarray(matrix, dtype=float)
    mag = np.abs(mat)

    # handle empty input
    if mag.size == 0:
        return np.array([])

    # normalize safely
    if vmax is None:
        vmax = mag.max()
        if vmax == 0:
            vmax = 1.0
    mag = mag / vmax

    if vmin is None:
        vmin = 1e-20  # default minimum magnitude to avoid log(0)
    # avoid log(0) without in-place assignment

    return 20 * np.log10(mag + vmin)


def align_to_common_time(fields_and_coords, *, align_to_shorter=False):
    """Interpolate multiple transient fields to a common time grid.

    When simulating separate planes, each call to ``eSDIva`` may produce a
    different ``t0`` and number of time samples ``Nt``.  This function
    reconstructs the individual time vectors, computes a shared time axis,
    and interpolates every field onto it.

    Parameters
    ----------
    fields_and_coords : list of (pressure, coords) tuples
        Each element is a ``(pressure, coords)`` pair as returned by
        ``eSDIva.__call__`` in transient mode.  ``coords`` must contain
        ``"t0"`` (float) and ``"dt"`` (float).
    align_to_shorter : bool, optional
        If ``False`` (default), the common time grid spans the full range
        from the earliest start to the latest end across all fields.
        Regions where a field has no data are zero-padded.

        If ``True``, the common time grid is restricted to the overlapping
        interval (latest start to earliest end).  This preserves the old
        behavior and raises ``ValueError`` if there is no overlap.

    Returns
    -------
    common_time : ndarray
        Shared time vector in seconds.
    aligned_fields : list of ndarray
        Each field interpolated along axis 0 (time) to *common_time*.

    Raises
    ------
    ValueError
        If any ``coords`` dict is missing ``"t0"`` or ``"dt"``, or if
        ``align_to_shorter=True`` and there is no overlapping time interval.

    Examples
    --------
    >>> pxz, cxz = sim(plane_xz, monochromatic=False)
    >>> pyz, cyz = sim(plane_yz, monochromatic=False)
    >>> common_t, [pxz_a, pyz_a] = align_to_common_time(
    ...     [(pxz, cxz), (pyz, cyz)]
    ... )
    """
    from scipy.interpolate import interp1d

    if not fields_and_coords:
        raise ValueError("fields_and_coords must be a non-empty list.")

    # Reconstruct individual time vectors
    time_vectors = []
    for p, c in fields_and_coords:
        if "t0" not in c or "dt" not in c:
            raise ValueError(
                "Each coords dict must contain 't0' and 'dt' keys "
                "(transient mode output)."
            )
        nt = p.shape[0]
        t = c["t0"] + np.arange(nt) * c["dt"]
        time_vectors.append(t)

    if align_to_shorter:
        # Old behavior: overlapping interval only
        t_start = max(t[0] for t in time_vectors)
        t_end = min(t[-1] for t in time_vectors)
        if t_start >= t_end:
            raise ValueError(
                f"No overlapping time interval: max(t_start)={t_start:.3e}, "
                f"min(t_end)={t_end:.3e}."
            )
    else:
        # New default: full range, zero-padded
        t_start = min(t[0] for t in time_vectors)
        t_end = max(t[-1] for t in time_vectors)

    # Use finest resolution
    dt_common = min(c["dt"] for _, c in fields_and_coords)
    common_time = np.arange(t_start, t_end, dt_common)

    # Interpolate each field along time axis (axis 0)
    aligned_fields = []
    for (p, _), t in zip(fields_and_coords, time_vectors):
        # Flatten spatial dims for interpolation, then reshape back
        orig_shape = p.shape  # (Nt, ...)
        spatial_shape = orig_shape[1:]
        p_flat = p.reshape(orig_shape[0], -1)  # (Nt, N_spatial)

        interp_fn = interp1d(
            t,
            p_flat,
            axis=0,
            kind="linear",
            bounds_error=False,
            fill_value=0.0,
        )
        p_interp = interp_fn(common_time)  # (Nt_common, N_spatial)
        aligned_fields.append(p_interp.reshape(len(common_time), *spatial_shape))

    return common_time, aligned_fields
