"""Shared base class for Reception and ReceptionConventional.

`ReceptionBase` holds everything common to both backends: the patch-state
extraction (`_refresh_sub_elem_attributes`), runtime parameter update (`set`),
scatterer/excitation helpers, and the backend-agnostic public API built on each
subclass's own ``pulse_echo_rf`` / ``_compute_rf_inner`` core — ``sequence_rf``,
``synthetic_aperture_rf`` and ``scan_focusline``. Each subclass only adds its
constructor, time-grid helper, SIR algorithm (``_compute_rf_inner``) and the two
convention-defining wrappers, so the algorithmic flow stays readable.

Output axis convention is ``[emission, reception, Nt]`` (channels before time):
``pulse_echo_rf`` → ``(Erx, Nt)`` / ``(P, Erx, Nt)``; ``sequence_rf`` →
``(Nev, Erx, Nt)``; ``synthetic_aperture_rf`` → ``(Ntx_grp, Erx, Nt)``.
"""

import json
import sys
import time
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyvista as pv
from scipy.signal import decimate, hilbert

from esdiva.hsir.sir_temporal import compute_h_sir
from esdiva.plotting import add_transducer_mesh
from esdiva.simulation_base import SimulationBase
from esdiva.utilities.helper_functions import (
    announce_eta as _announce_eta,
)
from esdiva.utilities.helper_functions import (
    compute_time_grid,
    create_3D_spatial_grid_from_points,
)

# Phases tracked in ``time_log`` (seconds) so the cost of the geometric physics is
# separated from the signal processing: "time_grid_s" (building the SIR sample axes),
# "sir_s" (the SIR / closed-form SIR-spectrum kernels — the physics core), and "fft_s"
# (the FFT-domain two-way convolution + excitation/IR/attenuation filtering).
_TIME_LOG_KEYS = ("time_grid_s", "sir_s", "fft_s")

# RF-checkpoint fingerprint keys added after the first datasets were written; a
# folder whose stored fingerprint lacks them is resumed without comparing them.
_FINGERPRINT_ADDED_KEYS = ("tx_geometry", "rx_geometry", "rho", "alpha0", "freq_power")

# Output-size threshold above which the heavy methods warn / auto-decimate.
_SIZE_WARN_BYTES = 2 * 1024**3  # 2 GiB

# Target number of scatterers per depth bin in the pulse-echo fast path (see
# _auto_depth_bins for why binning helps and how the count is chosen). It plays two
# roles: with fewer scatterers than this, binning is skipped entirely; above it, the
# automatic rule aims for roughly this many scatterers per bin — empirically the sweet
# spot where the savings from shorter per-bin time windows still outweigh the fixed
# per-bin overhead (SIR rebuild + FFT setup).
_MIN_SCATTERERS_PER_BIN = 100


def _warn_if_rx_delays_apods_not_default(rx):
    """Warn when RX delays are nonzero or apodization is non-uniform.

    Reception applies the RX delays and apodization PER RECEIVE ELEMENT inside the
    SIR (each element's trace is time-shifted by its delay and scaled by its
    apodization weight); it does NOT sum over receive elements. That is intentional
    so receive-side weighting can be modelled, but it means a weighted/focused RX
    transducer changes the raw per-element RF. Detection is value-based: only fires
    when the weights would actually affect the signal (so an unfocused RX, or
    ``rx = tx.copy()`` of an unfocused TX, stays silent).
    """
    if np.any(np.asarray(rx.delays) != 0.0) or not np.allclose(rx.apodization, 1.0):
        warnings.warn(
            "RX delays/apodization applied per receive element (no receive sum). "
            "For raw channel data, reset them on the receive array first "
            "(rx.delays[:] = 0; rx.apodization[:] = 1), e.g. when it was used "
            "to transmit before.",
            UserWarning,
            stacklevel=3,
        )


def _anti_alias_decimate(rf, q):
    """Anti-aliased decimation along the last (time) axis (linear-phase FIR)."""
    q = int(q)
    if q <= 1:
        return rf
    return decimate(rf, q, axis=-1, ftype="fir").astype(np.float32)


def _countdown(est_bytes, label, enabled):
    """Print a 10 s abortable countdown before a heavy computation."""
    if not enabled or not sys.stdout.isatty():
        return
    print(
        f"{label}: estimated ~{est_bytes / 1024**3:.2f} GiB. Starting in 10 s — "
        f"Ctrl-C now to abort and fix inputs."
    )
    for s in range(10, 0, -1):
        print(f"  {s:2d} ...", end="\r", flush=True)
        time.sleep(1)
    print(" " * 20, end="\r")


class ReceptionBase(SimulationBase):
    """Shared state + public API for `Reception` and `ReceptionConventional`.

    Subclasses provide the constructor (setting ``tx``/``rx``/``c``/``fs``/…),
    a per-backend ``_SETTABLE`` map, the SIR core ``_compute_rf_inner`` and its
    convention wrappers ``pulse_echo_rf`` / ``_compute_rf_inner``. Everything else
    (patch extraction, ``set``, input validation, ``sequence_rf`` /
    ``synthetic_aperture_rf`` / ``scan_focusline``) lives here.
    """

    if TYPE_CHECKING:
        # Provided by the concrete Reception / ReceptionConventional classes.
        tx: Any
        rx: Any
        c: float
        fs: float
        rho: float
        alpha0: float | None
        freq_power: float
        verbose: bool
        excitation: Any
        _SETTABLE: dict

        def _compute_rf_inner(
            self, *args: Any, **kwargs: Any
        ) -> tuple[np.ndarray, dict]: ...

    def pulse_echo_rf(
        self,
        scatterer_positions_mm,
        amplitudes=None,
        *,
        per_scatterer=False,
        downsampling=None,
        out_path=None,
        checkpoint_chunks=1,
    ):
        """Pulse-echo RF from point scatterers.

        The core reception primitive: amplitude-weighted superposition of each
        scatterer's pulse-echo response ``v_pe ⊛ h_tx ⊛ h_rx``; the single physical ∂³
        stays on the band-limited excitation / impulse-response chain (``e ⊛ h_e ⊛ h_r``).
        Field II uses the same convention, so this equals Field II ``calc_scat``
        (≡ ``calc_hhp`` for a unit point, corr 1.0000).

        ``per_scatterer=True`` keeps each scatterer separate (PSF); ``False`` sums
        them. ``coords["t0"]`` is beam-axis referenced (TX bulk ``delays.max()``
        subtracted) so downstream beamforming needs no per-line correction.

        Parameters
        ----------
        scatterer_positions_mm : (N_scat, 3) numpy.ndarray
            Scatterer positions in mm.
        amplitudes : (N_scat,) numpy.ndarray or None, default None
            Scattering coefficient at each position. None defaults to ones.
        per_scatterer : bool, default False
            If False, sum over scatterers → ``(Erx, Nt)``. If True →
            ``(N_scat, Erx, Nt)`` (PSF per point).
        downsampling : int or None, default None
            Anti-aliased time decimation factor.
        out_path : str or pathlib.Path or None, default None
            Checkpoint folder (an ``RFDataset``): the acquisition is written
            to disk as it progresses and a re-run resumes instead of starting
            over — use with ``checkpoint_chunks`` for hours-long phantoms.
        checkpoint_chunks : int, default 1
            Scatterer chunks checkpointed separately (requires ``out_path``);
            the RF is linear in the scatterers, so a crash costs at most one
            chunk. Incompatible with ``per_scatterer=True``.

        Returns
        -------
        rf : (Erx, Nt) or (N_scat, Erx, Nt) numpy.ndarray
            Pulse-echo RF per receive element (channels before time).
        coords : dict
            Keys ``"t0"`` and ``"dt"`` (seconds).

        Raises
        ------
        ValueError
            If ``out_path`` is combined with ``per_scatterer=True``.
        """
        if out_path is not None or checkpoint_chunks != 1:
            return self._checkpointed_pulse_echo(
                scatterer_positions_mm,
                amplitudes,
                per_scatterer=per_scatterer,
                downsampling=downsampling,
                out_path=out_path,
                checkpoint_chunks=checkpoint_chunks,
            )
        points_m, amps = self._validate_scatterer_inputs(
            scatterer_positions_mm, amplitudes
        )
        return self._compute_rf_inner(
            points_m,
            amps,
            downsampling=downsampling,
            per_scatterer=per_scatterer,
        )

    # ``sim(...)`` is the ergonomic alias for the most common operation.
    def __call__(self, *args, **kwargs):
        return self.pulse_echo_rf(*args, **kwargs)

    # ------------------------------------------------------------------
    # Per-phase timing (time_grid / SIR kernel / FFT convolution)
    # ------------------------------------------------------------------

    def _reset_time_log(self):
        """Zero the per-phase wall-clock log at the start of an RF computation."""
        self.time_log = dict.fromkeys(_TIME_LOG_KEYS, 0.0)

    def _timed_h_sir(self, *args, **kwargs):
        """``compute_h_sir`` timed into ``time_log["sir_s"]`` (the SIR kernel cost)."""
        with self._timer("sir_s"):
            return compute_h_sir(*args, **kwargs)

    def _fmt_time_log(self):
        """One-line ``time_grid/sir/fft`` breakdown of the last RF computation."""
        tl = dict.fromkeys(_TIME_LOG_KEYS, 0.0) | getattr(self, "time_log", {})
        return (
            f"time_grid {tl['time_grid_s']:.2f}s, sir {tl['sir_s']:.2f}s, "
            f"fft {tl['fft_s']:.2f}s"
        )

    # ------------------------------------------------------------------
    # Shared state management + runtime config
    # ------------------------------------------------------------------

    def _refresh_sub_elem_attributes(self):
        """Extract patch arrays from both TX and RX transducers."""
        (
            self._tx_centers,
            self._tx_apod,
            self._tx_delays,
            self._tx_M,
            self._tx_wx,
            self._tx_wy,
            self._tx_sub_el_idx,
            self._tx_eu,
            self._tx_ev,
        ) = self._patch_arrays(self.tx)
        (
            self._rx_centers,
            self._rx_apod,
            self._rx_delays,
            self._rx_M,
            self._rx_wx,
            self._rx_wy,
            self._rx_sub_el_idx,
            self._rx_eu,
            self._rx_ev,
        ) = self._patch_arrays(self.rx)
        self._tx_wx_max, self._tx_wy_max = (
            float(self._tx_wx.max()),
            float(self._tx_wy.max()),
        )
        self._rx_wx_max, self._rx_wy_max = (
            float(self._rx_wx.max()),
            float(self._rx_wy.max()),
        )

    def set(self, name: str, value):
        """Update a simulation parameter at runtime.

        Parameters
        ----------
        name : str
            A key of the subclass ``_SETTABLE`` map, or ``"tx"`` / ``"rx"``.
        value : object
            New value for the parameter.

        Raises
        ------
        ValueError
            If name is not a recognized parameter.
        TypeError
            If value has the wrong type.
        """
        if name in ("tx", "rx"):
            setattr(self, name, value)
            self._refresh_sub_elem_attributes()
            return
        self._apply_settable(name, value)

    def _extract_rx_element_patches(self):
        """Pre-extract per-RX-element patch arrays."""
        return self._group_patches_by_element(
            int(self.rx.delays.shape[0]),
            self._rx_sub_el_idx,
            (
                self._rx_centers,
                self._rx_wx,
                self._rx_wy,
                self._rx_apod,
                self._rx_delays,
                self._rx_eu,
                self._rx_ev,
            ),
        )

    def _rx_groups(self, focused_sum):
        """Receive patch groups feeding the per-element / per-line SIR.

        ``focused_sum`` → ONE group holding every RX patch (the kernel sums it into a
        single beamformed line, Field II ``calc_scat``'s internal receive sum); else
        one group per receive element → raw per-channel RF. Each group is the tuple
        ``(centers, wx, wy, apod, delays, eu, ev)`` of that group's patch arrays.
        """
        if focused_sum:
            return [
                (
                    self._rx_centers,
                    self._rx_wx,
                    self._rx_wy,
                    self._rx_apod,
                    self._rx_delays,
                    self._rx_eu,
                    self._rx_ev,
                )
            ]
        return self._extract_rx_element_patches()

    def _oneway_time_grid(self, points_m, aperture):
        """Far-field SIR sample grid for one aperture (``"tx"`` or ``"rx"``).

        Wraps ``compute_time_grid`` with that aperture's patch centres, largest patch
        dimensions and focusing delays. Returns ``(time_grid, t0, dt, T)``: the sampled
        time axis and its origin ``t0`` (s), step ``dt`` (s) and length ``T`` (samples),
        sized to cover the trapezoidal SIR of every scatterer.
        """
        if aperture == "tx":
            M, centers, wx_max, wy_max, delays = (
                self._tx_M,
                self._tx_centers,
                self._tx_wx_max,
                self._tx_wy_max,
                self.tx.delays,
            )
        else:
            M, centers, wx_max, wy_max, delays = (
                self._rx_M,
                self._rx_centers,
                self._rx_wx_max,
                self._rx_wy_max,
                self.rx.delays,
            )
        return compute_time_grid(
            points_m.shape[0],
            M,
            points_m,
            centers,
            wx_max,
            wy_max,
            self.c,
            self.fs,
            delays,
            verbose=False,
        )

    def _finalize(self, rf, pe_t0, dt, focused_sum, downsampling):
        """Beamforming ``t0``, coords dict, and optional anti-aliased decimation.

        ``coords["t0"]`` is the **beamforming time reference**, not the literal
        instant of the first RF sample: it is set so that a scatterer's echo peaks at
        its geometric round-trip time ``(|p − r_tx| + |p − r_rx|)/c``. A delay-and-sum
        can then read the sample at ``(t_tx + t_rx − t0)/dt`` with no further
        correction — the convention Field II users reach through USTB, and the one
        MUST gets for free from a zero-phase pulse. Three shifts build it:

        - **TX/RX focusing bulk.** ``pe_t0`` counts from the first-firing element, so
          the transmit bulk ``tx.delays.max()`` (the last-firing element's delay) is
          subtracted to put the origin on the beam axis; the RX bulk likewise.
        - **Elevation lens transit.** A cylindrical lens is a RECESSED surface: its
          patches lie on an arc whose centre sits at ``z = −sag``, behind the rim
          plane the beamformer measures depth from. Every patch is therefore
          farther from an on-axis target than the face plane suggests — at the lens
          focus, uniformly by one sag ``R − √(R² − (h/2)²)``, which is exactly the
          condition that makes rim and centre equidistant and focuses the beam. The
          echo thus arrives one lens transit LATE relative to the ``2z/c`` a
          beamformer assumes, so the sag is SUBTRACTED from ``t0`` (TX once, RX
          once) to put the echo back at its geometric depth. Flat apertures have
          zero sag. Measured on a point target at the lens focus: with the term
          subtracted the target lands within 0.005 mm of truth; adding it instead
          places the image 2 sags (0.34 mm here) too deep, and omitting it
          altogether 1 sag too deep.
        - **Two-way pulse centre.** The band-limited echo peaks half a pulse after the
          geometric arrival (see `_pulse_center_lag_s`); subtracting that lag here is
          what makes the naive delay-and-sum land on the peak. The value stays in
          ``coords["pulse_center_lag_s"]`` as provenance — it is already applied, so a
          beamformer must NOT add it again.
        """
        t0 = pe_t0 - float(np.max(self.tx.delays)) - float(np.max(self.rx.delays))
        t0 -= (self.tx.elevation_lens_sag + self.rx.elevation_lens_sag) / self.c
        lag = self._pulse_center_lag_s()
        t0 -= lag
        coords = {"t0": t0, "dt": dt, "pulse_center_lag_s": lag}
        if downsampling is not None and int(downsampling) > 1:
            step = int(downsampling)
            rf = _anti_alias_decimate(rf, step)  # anti-aliased along last (time) axis
            coords["dt"] = dt * step
        return rf, coords

    def _pulse_center_lag_s(self) -> float:
        """Envelope-centre lag of the two-way pulse (seconds), removed from ``t0``.

        The received waveform is the electric drive convolved with the transmit
        and receive element impulse responses, ``e ⊛ h_tx ⊛ h_rx``. Three bursts
        of lengths ``L_e``, ``L_tx``, ``L_rx`` convolve to ``N = L_e + L_tx +
        L_rx − 2`` samples; each factor has a symmetric envelope, so the two-way
        envelope peaks at the centre of that support, ``(N − 1)/2`` samples after
        the geometric arrival. A delay-and-sum reads samples at the geometric
        round-trip time, so it would land this lag BEFORE the echo peak — an axial
        bias of ``c·lag/2`` (0.5 mm for a 5 MHz two-cycle pulse model). `_finalize`
        subtracts it from ``coords["t0"]`` so the naive lookup is already correct.
        It depends only on the pulse model and ``fs`` — never on the phantom.
        """

        def length(
            sig,
        ):  # samples along time (axis 0 also for a per-element (L, E) pulse)
            return 1 if sig is None else int(np.asarray(sig).shape[0])

        n_wave = (
            length(self._resolve_excitation())
            + length(self.tx.impulse_response)
            + length(self.rx.impulse_response)
            - 2
        )
        return (n_wave - 1) / 2.0 / self.fs

    def _accumulate_depth_bins(self, points_m, n_bins, per_bin_fn):
        """Compute the RF one depth bin at a time and sum onto one shared time axis.

        Scatterers are sorted by distance to the transmit aperture centroid (a proxy
        for their echo arrival time) and split into ``n_bins`` groups of equal size.
        ``per_bin_fn(idx)`` computes one group's RF on a time grid just long enough
        for that group's arrivals, and returns ``(rf_bin, n0)`` where ``n0`` is the
        integer sample index at which that grid starts on the shared global time axis
        (see `_snap_to_lattice`). Because every bin's samples land exactly on that
        shared axis, recombining is a plain addition into ``rf[:, n0:n0+len]`` —
        no interpolation or resampling anywhere.
        """
        center = np.asarray(self._tx_centers, dtype=np.float64).mean(axis=0)
        order = np.argsort(np.linalg.norm(points_m - center, axis=1))
        results = [per_bin_fn(idx) for idx in np.array_split(order, n_bins) if idx.size]
        n_out = results[0][0].shape[0]
        nt_total = max(off + r.shape[1] for r, off in results)
        rf = np.zeros((n_out, nt_total), dtype=np.float32)
        for r, off in results:
            rf[:, off : off + r.shape[1]] += r
        return rf

    def _auto_depth_bins(self, points_m, n_out):
        """Choose how many depth bins to split the scatterers into (1 = no binning).

        Why bin at all: each scatterer's echo occupies a short time window around its
        round-trip arrival ``2·|r|/c``, but a single computation over ALL scatterers
        must use a time grid spanning from the earliest to the latest arrival. With
        scatterers spread over centimetres of depth that grid is long and mostly
        empty, and its FFT length ``nfft`` (and, for the spectral form, the number of
        in-band frequency bins ∝ ``nfft``) grows with the depth span. Splitting the
        scatterers into depth-ordered groups lets each group use a grid only as long
        as its own arrival window — much shorter transforms, same summed RF.

        How the count is chosen:

        1. Don't bin when it cannot pay: fewer than ``_MIN_SCATTERERS_PER_BIN``
           scatterers, fewer than 2 output channels, or all scatterers at the same
           depth (arrival spread under one sample).
        2. Otherwise target ~``_MIN_SCATTERERS_PER_BIN`` scatterers per bin
           (``P // _MIN_SCATTERERS_PER_BIN``). More bins mean shorter windows but
           also more fixed per-bin overhead (SIR rebuild + FFT setup), and ``nfft``
           can never drop below the excitation length — so past this occupancy,
           extra bins are pure overhead. This target is the empirical balance.
        3. Never more bins than the arrival spread in samples: a bin thinner than
           one sample cannot shrink its window any further.
        """
        P = points_m.shape[0]
        if P < _MIN_SCATTERERS_PER_BIN or n_out < 2:
            return 1
        center = np.asarray(self._tx_centers, dtype=np.float64).mean(axis=0)
        arrival = 2.0 * np.linalg.norm(points_m - center, axis=1) / self.c
        spread = float(arrival.max() - arrival.min()) * self.fs  # samples
        if spread < 1.0:  # all scatterers at one depth — binning buys nothing.
            return 1
        return max(1, min(P // _MIN_SCATTERERS_PER_BIN, int(spread)))

    def _validate_scatterer_inputs(self, positions_mm, amplitudes):
        """Normalise and validate positions + amplitudes, return (points_m, amps).

        ``positions_mm`` may also be a grid dict (``x_extent``/``dx``/… keys in mm,
        exactly as `Emission` takes): the regular lattice of point targets it
        describes is built automatically — handy with ``per_scatterer=True`` to map
        the PSF across the field. A regular lattice is NOT a tissue phantom (its
        periodicity returns coherent lattice echoes, not speckle); for phantoms
        draw random scatterers, e.g. with
        [make_phantom][esdiva.utilities.phantom.make_phantom].

        A single acquisition sees ONE cloud, so a per-event ``(N_events, N_scat,
        3)`` stack of moving scatterers is refused here — that shape belongs to
        ``sequence_rf``, which fires one emission per event.
        """
        if isinstance(positions_mm, dict):
            # Grid dict → regular lattice of unit point targets (already metres).
            *_, points_m = create_3D_spatial_grid_from_points(positions_mm)
            points_m = points_m.astype(np.float32)
        else:
            pts_mm = np.asarray(positions_mm, dtype=np.float32)
            if pts_mm.ndim == 1 and pts_mm.shape[0] == 3:
                pts_mm = pts_mm.reshape(1, 3)
            if pts_mm.ndim == 3:
                raise ValueError(
                    f"scatterer positions have shape {pts_mm.shape}: a 3-D "
                    "(N_events, N_scat, 3) stack describes a MOVING cloud, one "
                    "cloud per emission. A single acquisition has one cloud — "
                    "pass (N_scat, 3) here, or use sequence_rf() for motion."
                )
            points_m = pts_mm * np.float32(1e-3)
        P = points_m.shape[0]
        if amplitudes is None:
            amps = np.ones(P, dtype=np.float32)
        else:
            amps = np.asarray(amplitudes, dtype=np.float32)
            if amps.shape[0] != P:
                raise ValueError(
                    f"amplitudes length ({amps.shape[0]}) must match "
                    f"number of positions ({P})."
                )
        return points_m, amps

    @staticmethod
    def _per_event_cloud(positions_mm, amplitudes, n_events):
        """Resolve a static or per-event scatterer cloud into an event indexer.

        A sequence may hold the medium still (one cloud, reused every emission)
        or let it move: blood in a vessel travels ``v/PRF`` between emissions,
        and it is exactly that inter-emission displacement — a round-trip path
        change of twice the axial step — that a Doppler estimator reads as
        phase. Both are expressed by the shape of the input: ``(N_scat, 3)``
        holds still, ``(N_events, N_scat, 3)`` gives each emission its own
        cloud. Amplitudes follow the same rule, so a scatterer that leaves the
        region of interest (or a contrast bubble that is destroyed) is retired
        by setting its amplitude to zero for the later events.

        Parameters
        ----------
        positions_mm : (N_scat, 3) or (N_events, N_scat, 3) numpy.ndarray or dict
            Scatterer positions in mm, or a grid dict (static clouds only).
        amplitudes : (N_scat,) or (N_events, N_scat) numpy.ndarray or None
            Scattering amplitudes. None defaults to ones.
        n_events : int
            Number of TX events in the sequence.

        Returns
        -------
        pick : callable
            ``pick(i)`` returns the ``(positions, amplitudes)`` of event ``i``.
        moving : bool
            True when the cloud differs between events.

        Raises
        ------
        ValueError
            If a per-event positions/amplitudes array does not have one entry
            per TX event, or the two disagree on the scatterer count.
        TypeError
            If a grid dict is combined with per-event amplitudes — a lattice is
            a fixed map of point targets, it has no trajectory.
        """
        if isinstance(positions_mm, dict):
            if amplitudes is not None and np.asarray(amplitudes).ndim == 2:
                raise TypeError(
                    "a grid dict describes one fixed lattice of point targets, "
                    "so it cannot carry per-event amplitudes; pass explicit "
                    "(N_events, N_scat, 3) positions instead."
                )
            return (lambda i: (positions_mm, amplitudes)), False

        pos = np.asarray(positions_mm, dtype=np.float32)
        moving = pos.ndim == 3
        if moving and pos.shape[0] != n_events:
            raise ValueError(
                f"moving scatterer positions have {pos.shape[0]} events but the "
                f"sequence has {n_events} TX events — the first axis of a "
                "(N_events, N_scat, 3) array is one cloud per emission."
            )
        n_scat = pos.shape[1] if moving else pos.shape[0]

        if amplitudes is None:

            def pick_static_amp(i):
                return pos[i] if moving else pos, None

            return pick_static_amp, moving

        amps = np.asarray(amplitudes, dtype=np.float32)
        amps_per_event = amps.ndim == 2
        if amps_per_event:
            if amps.shape[0] != n_events:
                raise ValueError(
                    f"per-event amplitudes have {amps.shape[0]} events but the "
                    f"sequence has {n_events} TX events."
                )
            if amps.shape[1] != n_scat:
                raise ValueError(
                    f"per-event amplitudes hold {amps.shape[1]} scatterers but "
                    f"the positions hold {n_scat}."
                )

        def pick(i):
            return (pos[i] if moving else pos, amps[i] if amps_per_event else amps)

        return pick, moving or amps_per_event

    # ------------------------------------------------------------------
    def show(
        self,
        scatterer_positions_mm=None,
        amplitudes=None,
        *,
        TX_color="Delays",
        RX_color="Delays",
        TX_show_edges=False,
        RX_show_edges=False,
        TX_kwargs=None,
        RX_kwargs=None,
        window_size=(900, 700),
        notebook=None,
        jupyter_backend=None,
        legend=True,
        scale=1.0,
        save_path=None,
        off_screen=None,
        return_plotter=False,
        db_scale=True,
        **kwargs,
    ):
        """Interactive 3-D preview of the pulse-echo setup (TX, RX, scatterers).

        Renders the transmit and receive apertures (their patch meshes, in mm)
        and the scatterer cloud, each point coloured by its scattering
        amplitude and faded in proportion to it — a quick visual check that
        positions, units and aperture poses are what the simulation will see.
        When TX and RX are the same object the aperture is drawn once.

        Parameters
        ----------
        scatterer_positions_mm : (N_scat, 3) array-like, optional
            Scatterer positions in mm. None draws only the apertures. A moving
            cloud ``(N_events, N_scat, 3)`` (as `sequence_rf` takes) is drawn at
            its FIRST emission — there is no single pose for a sequence.
        amplitudes : (N_scat,) array-like, optional
            Scattering amplitude per point. None defaults to ones
            (all points fully opaque). Per-event ``(N_events, N_scat)``
            amplitudes are likewise shown for the first emission.
        TX_color : str or tuple, default "Delays"
            Colour of the transmit aperture. Any PyVista colour (name, hex
            string or RGB tuple) paints the mesh uniformly. The special strings
            ``"Delays"`` / ``"Apodization"`` instead colour each patch by that
            beamforming quantity with a colour bar, as ``transducer.show()``
            does. When TX and RX show the SAME quantity, one shared colour bar
            (right side, common colour range) serves both; different
            quantities get the TX bar on the left and the RX bar on the right.
        RX_color : str or tuple, default "Delays"
            Same as ``TX_color``, for the receive aperture.
        TX_show_edges : bool, default False
            Draw the patch edges of the transmit aperture mesh.
        RX_show_edges : bool, default False
            Draw the patch edges of the receive aperture mesh.
        TX_kwargs : dict, optional
            Extra keyword arguments for the transmit aperture's
            ``add_transducer_mesh`` call (e.g. ``{"cmap": "viridis",
            "opacity": 0.5}``); they override the defaults above.
        RX_kwargs : dict, optional
            Same as ``TX_kwargs``, for the receive aperture.
        window_size : (int, int)
            Pixel dimensions of the render window.
        notebook : bool, optional
            Render inside a Jupyter notebook. Default None: auto-detect (inline in
            Jupyter, a desktop window elsewhere).
        jupyter_backend : str, optional
            Backend string passed to PyVista (``'static'``, ``'trame'`` …).
        legend : bool, default True
            Draw the TX/RX/Scatterers legend. Note the colour bars belong to
            the ``"Delays"``/``"Apodization"`` aperture colouring — pass plain
            colours (e.g. ``TX_color="lightsteelblue"``) to remove them.
        scale : float, default 1.0
            Global resolution multiplier. Enlarges the render window, every font
            (grid, aperture tags, colour bars) and the saved screenshot together,
            so a higher value yields a larger, sharper image without changing the
            framing (e.g. ``scale=3`` for print figures).
        save_path : str or pathlib.Path, optional
            Screenshot file path (e.g. ``"setup.png"``). When given, the
            scene is rendered off-screen and saved instead of opening a
            window.
        off_screen : bool, optional
            Render without opening a window. ``None`` (default) renders off-screen
            only when ``save_path`` is given. Set ``True`` when ``return_plotter``
            is used to screenshot in a headless/batch run — otherwise the returned
            plotter has nothing rendered and ``plotter.screenshot()`` raises
            "Nothing to screenshot".
        return_plotter : bool, default False
            Return the PyVista ``Plotter`` object instead of showing or saving the
            scene. Useful for further customisation (e.g. camera position, extra
            meshes) before calling ``plotter.show()`` or ``plotter.screenshot()``.
            The axis grid is then NOT drawn, so the caller can apply their own
            ``plotter.show_grid(...)`` settings.
        db_scale : bool, default True
            When True, the scatterer amplitudes are converted to dB scale for
            visualization.
        **kwargs
            Forwarded to the scatterer ``add_mesh`` call (e.g. ``point_size``).

        Returns
        -------
        pyvista.Plotter or None
            The plotter (scene assembled, grid and rendering left to the
            caller) when ``return_plotter=True``; otherwise None.
        """
        if off_screen is None:
            off_screen = save_path is not None
        plotter = pv.Plotter(
            window_size=tuple(int(round(s * scale)) for s in window_size),
            notebook=notebook,
            off_screen=off_screen,
        )

        # One colour bar when both apertures show the SAME quantity: PyVista merges
        # scalar bars by title, so giving both meshes the same title shares the bar.
        # For "Delays" a common colour range is set so the shared bar is truthful
        # for both apertures ("Apodization" is already fixed to [0, 1]).
        shared = (
            self.rx is not self.tx
            and TX_color == RX_color
            and TX_color in ("Delays", "Apodization")
        )
        shared_clim = None
        if shared and TX_color == "Delays":
            d = np.concatenate([np.asarray(self.tx.delays), np.asarray(self.rx.delays)])
            shared_clim = [float(d.min()), float(d.max())]

        def _add_aperture(trans, color, show_edges, label, side, user_kwargs):
            # "Delays"/"Apodization" → colour patches by that beamforming scalar;
            # anything else is a uniform PyVista colour. Both go through
            # `add_transducer_mesh` so they share its lighting settings.
            opts = {"show_edges": show_edges, "label": label}
            if color in ("Delays", "Apodization"):
                title = "Delays (s)" if color == "Delays" else color
                if not shared:
                    title = f"{label} {title}"
                opts["scalars"] = color
                opts["scalar_bar_args"] = {
                    "title": title,
                    "title_font_size": int(20 * scale),
                    "label_font_size": int(18 * scale),
                    "vertical": True,
                    "position_x": 0.03 if side == "left" else 0.88,
                    "position_y": 0.35,
                    "height": 0.4,
                }
                if shared_clim is not None:
                    opts["clim"] = shared_clim
            else:
                opts["color"] = color
            opts.update(user_kwargs or {})
            mesh = trans.get_mesh()
            add_transducer_mesh(mesh, plotter=plotter, **opts)
            # Floating "TX"/"RX" tag just behind the aperture face (outside the
            # imaged field), so each probe is identifiable at a glance.
            xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
            tag_pos = np.array(mesh.center, dtype=np.float64)
            tag_pos[2] = zmin - 0.05 * max(xmax - xmin, ymax - ymin, 1.0)
            plotter.add_point_labels(
                [tag_pos],
                [label],
                font_size=int(16 * scale),
                bold=True,
                shape=None,
                show_points=False,
                always_visible=True,
            )

        if self.rx is self.tx:
            _add_aperture(
                self.tx, TX_color, TX_show_edges, "TX = RX", "right", TX_kwargs
            )
        else:
            # Shared bar sits on the right; otherwise TX bar left, RX bar right.
            _add_aperture(
                self.tx,
                TX_color,
                TX_show_edges,
                "TX",
                "right" if shared else "left",
                TX_kwargs,
            )
            _add_aperture(self.rx, RX_color, RX_show_edges, "RX", "right", RX_kwargs)

        if scatterer_positions_mm is not None:
            pos_show, amp_show = scatterer_positions_mm, amplitudes
            # A moving cloud (N_events, N_scat, 3) has no single pose to draw;
            # preview the first emission, where the sequence starts.
            if not isinstance(pos_show, dict) and np.ndim(pos_show) == 3:
                pos_show = np.asarray(pos_show)[0]
                if amp_show is not None and np.ndim(amp_show) == 2:
                    amp_show = np.asarray(amp_show)[0]
            points_m, amps = self._validate_scatterer_inputs(pos_show, amp_show)
            cloud = pv.PolyData(np.asarray(points_m, dtype=np.float64) * 1e3)
            # Fade each point by |amplitude| so weak scatterers recede visually.
            a = np.abs(amps.astype(np.float64))
            peak = a.max() if a.size and a.max() > 0 else 1.0

            a_norm = a / (peak + 1e-12)  # avoid divide-by-zero

            if db_scale:
                a_db = 20 * np.log10(a_norm + 1e-12)  # avoid log(0)
                amplitude = np.clip(a_db, -60, 0)  # clip to [-60 dB, 0 dB]
                opacity = "sigmoid"
                scale_label = "(dB)"
            else:
                amplitude = a  # linear scale
                opacity = a / peak  # linear opacity
                scale_label = "(a.u.)"

            cloud["Amplitude"] = amplitude
            defaults = {
                "scalars": "Amplitude",
                "cmap": "binary",
                "opacity": opacity,
                "render_points_as_spheres": True,
                "point_size": 5 * scale,
                # Horizontal amplitude bar, bottom-centred, clear of the aperture
                # colour bars on the left/right edges.
                "show_scalar_bar": True,
                "scalar_bar_args": {
                    "title": f"Amplitude {scale_label}",
                    "title_font_size": int(20 * scale),
                    "label_font_size": int(18 * scale),
                    "vertical": False,
                    "position_x": 0.35,
                    "position_y": 0.03,
                    "width": 0.5,
                },
                "clim": [-60, 0] if db_scale else [0, 1],
                "label": "Scatterers",
            }
            for key, val in defaults.items():
                kwargs.setdefault(key, val)
            plotter.add_mesh(cloud, **kwargs)

        if legend:
            plotter.add_legend()
        plotter.add_axes(label_size=(0.1, 0.1, 0.1))
        # With return_plotter the axis grid is left to the caller (their own
        # show_grid settings would stack on top of this one).
        if not return_plotter:
            plotter.show_grid(
                font_size=int(10 * scale),
                xtitle="X (mm)",
                ytitle="Y (mm)",
                ztitle="Z (mm)",
            )

        plotter.camera.up = (0, 0, -1)
        if return_plotter:
            return plotter
        if save_path is not None:
            plotter.screenshot(str(save_path))
            plotter.close()
        elif jupyter_backend is not None:
            plotter.show(jupyter_backend=jupyter_backend)
        else:
            plotter.show()

    # ------------------------------------------------------------------
    def sequence_rf(
        self,
        scatterer_positions_mm,
        amplitudes,
        tx_events,
        *,
        downsampling=None,
        out_path=None,
        checkpoint_chunks=1,
    ):
        """Pulse-echo RF for a sequence of TX events (emission basis: PW/DW/...).

        Each event sets the TX delays/apodization, then ``pulse_echo_rf`` is run
        (summed over scatterers). Useful as the emission basis for matrix imaging.

        MOVING SCATTERERS. The medium may move between emissions: give
        ``scatterer_positions_mm`` a ``(N_events, N_scat, 3)`` stack, one cloud
        per event, and each emission sees its own cloud. Blood travelling at
        ``v`` covers ``v/PRF`` between emissions, and the resulting round-trip
        path change (twice the axial step) is the inter-emission phase a Doppler
        estimator reads. eSDIva has no slow-time clock of its own, so the
        trajectory is yours to write — one line for constant flow::

            t = np.arange(n_events) / prf                       # slow-time, s
            pos = pos0[None] + v_mm_s[None] * t[:, None, None]  # (N_ev, N, 3)

        and any pulsatile, cardiac or decorrelating trajectory is the same call.
        ``amplitudes`` may vary per event too, as ``(N_events, N_scat)``: the
        scatterer count is fixed across the sequence, so a zero amplitude is how
        a scatterer that has left the region of interest — or a contrast bubble
        that has been destroyed — is retired.

        The scatterers are FROZEN during each emission. Motion is resolved only
        at the event rate, so the RF carries the phase shift BETWEEN emissions,
        not an intra-pulse Doppler frequency shift within one echo; velocities
        of clinical interest move a small fraction of a wavelength during a
        single pulse, which is why this is the standard flow model.

        With ``out_path``, the sequence is CHECKPOINTED: each event's RF is
        written to disk (one compressed file per event + a contents file) the
        moment it finishes, and re-running the same call on the same folder skips
        the completed events and resumes from the first missing one. The contents
        file fingerprints the full simulation (probe, medium, excitation,
        scatterers, events); re-running with anything changed raises instead of
        silently mixing incompatible data.

        ``checkpoint_chunks`` bounds the work lost to a crash WITHIN one event:
        the RF is linear in the scatterers, so the cloud is split into chunks
        that are simulated and checkpointed one file at a time, then summed.
        Every chunk carries four zero-amplitude "grid sentinel" points (just
        nearer than the nearest scatterer and just farther than the farthest,
        per aperture) so all chunks of an event share one time grid and their
        sum is sample-exact.

        Parameters
        ----------
        scatterer_positions_mm : (N_scat, 3) or (N_events, N_scat, 3) numpy.ndarray
            Scatterer positions in mm. A 2-D array holds the medium still for
            the whole sequence; a 3-D array gives every emission its own cloud
            (moving scatterers), and its first axis must match ``tx_events``.
        amplitudes : (N_scat,) or (N_events, N_scat) numpy.ndarray
            Scattering amplitude of each scatterer, either fixed for the
            sequence or per emission.
        tx_events : list of dict
            Each dict has ``"delays"`` and/or ``"apodization"`` ``(E,)`` arrays.
        downsampling : int or None, default None
            Anti-aliased time decimation factor applied per event.
        out_path : str or pathlib.Path or None, default None
            Checkpoint folder (created if missing). Events already completed
            there are skipped; each new event is written atomically on
            completion, so a crash costs at most the event in flight.
        checkpoint_chunks : int, default 1
            Number of scatterer chunks checkpointed per TX event (requires
            ``out_path``). With N chunks a crash costs at most 1/N of an
            event; pick it so one chunk takes ~10–15 minutes.

        Returns
        -------
        rf : (N_events, Erx, Nt) numpy.ndarray
            Per-event, per-receive-element RF (channels before time).
        coords : dict
            ``"t0"``/``"dt"`` of the first event, plus ``"t0_per_event"`` — an
            ``(N_events,)`` array of each event's beam-axis time origin.
            Events with differing focus have differing ``t0`` (the time grid
            depends on that event's delays, and on where its scatterers are);
            beamform each event with its own origin. ``dt`` is shared (one
            sampling rate); traces are zero-padded at the END to the common
            ``Nt``, so only the origin differs.

        Raises
        ------
        ValueError
            If ``checkpoint_chunks > 1`` without ``out_path``, if a per-event
            positions/amplitudes array does not carry one entry per TX event,
            or if ``tx`` and ``rx`` are the same object while events set
            delays/apodization (RX weights are per receive channel, so the
            event's TX weights would corrupt the receive traces — pass
            ``rx=tx.copy()``).
        TypeError
            If ``checkpoint_chunks > 1`` with a grid-dict scatterer input, or a
            grid dict is combined with per-event amplitudes.
        """
        n_ev = len(tx_events)
        n_chunks = int(checkpoint_chunks)
        if n_chunks < 1:
            raise ValueError("checkpoint_chunks must be >= 1.")
        if n_chunks > 1 and out_path is None:
            raise ValueError(
                "checkpoint_chunks > 1 requires out_path — it exists to bound "
                "the work lost to a crash, which needs on-disk checkpoints."
            )
        if n_chunks > 1 and isinstance(scatterer_positions_mm, dict):
            raise TypeError(
                "checkpoint_chunks needs explicit scatterer positions, not a grid dict."
            )
        if self.rx is self.tx and any(
            "delays" in ev or "apodization" in ev for ev in tx_events
        ):
            # Reception applies RX delays/apodization PER RECEIVE CHANNEL, so
            # setting the event's TX weights on a shared object would also
            # time-shift/weight every receive trace — silently corrupting the RF.
            raise ValueError(
                "tx and rx are the same transducer object: per-event TX delays/"
                "apodization would also be applied on receive. Pass separate "
                "instances (e.g. rx=tx.copy())."
            )

        dataset, done = None, set()
        if out_path is not None:
            dataset = self._open_sequence_dataset(
                out_path,
                scatterer_positions_mm,
                amplitudes,
                tx_events,
                downsampling,
                n_chunks,
            )
            done = set(dataset.completed)
            if done and self.verbose:
                print(
                    f"Resuming {out_path}: {len(done)}/{n_ev * n_chunks} "
                    "checkpoint files done."
                )

        pick_cloud, moving = self._per_event_cloud(
            scatterer_positions_mm, amplitudes, n_ev
        )
        if n_chunks > 1:
            # A static cloud pins ONE time grid for the whole sequence, so its
            # sentinels are computed once; a moving cloud needs its own per
            # event (see the chunk loop below).
            pos0_mm, _ = pick_cloud(0)
            n_scat = np.asarray(pos0_mm).shape[0]
            static_sentinels = None if moving else self._grid_sentinels_mm(pos0_mm)
            bounds = np.linspace(0, n_scat, n_chunks + 1).astype(int)

        orig_delays = self.tx.delays.copy()
        orig_apod = self.tx.apodization.copy()
        # Sequence-level ETA: extrapolate the first computed event over the
        # events still to simulate (resumed checkpoints are excluded).
        n_todo = n_ev * n_chunks - len(done)
        n_done_run, long_run = 0, False
        results, coords_out, t0_events = [], None, []
        try:
            for i, event in enumerate(tx_events):
                first = i * n_chunks
                if dataset is not None and all(
                    first + k in done for k in range(n_chunks)
                ):
                    continue  # already on disk from a previous run.
                if "delays" in event:
                    self.tx.delays = np.asarray(event["delays"], dtype=np.float32)
                if "apodization" in event:
                    self.tx.apodization = np.asarray(
                        event["apodization"], dtype=np.float32
                    )
                self._refresh_sub_elem_attributes()
                pos_ev, amp_ev = pick_cloud(i)
                if n_chunks > 1:
                    pos_mm = np.asarray(pos_ev, dtype=np.float64)
                    amp_arr = (
                        np.ones(pos_mm.shape[0], dtype=np.float32)
                        if amp_ev is None
                        else np.asarray(amp_ev, dtype=np.float32)
                    )
                    # Every chunk of ONE event must share a time grid or their
                    # partial RFs cannot be summed; a moved cloud has moved its
                    # near/far extremes, so its sentinels are recomputed here.
                    sent_ev = (
                        static_sentinels
                        if static_sentinels is not None
                        else self._grid_sentinels_mm(pos_mm)
                    )
                for k in range(n_chunks):
                    if dataset is not None and first + k in done:
                        continue
                    if n_chunks == 1:
                        pts_k, amp_k = pos_ev, amp_ev
                    else:
                        sl = slice(bounds[k], bounds[k + 1])
                        pts_k = np.concatenate([pos_mm[sl], sent_ev])
                        amp_k = np.concatenate(
                            [amp_arr[sl], np.zeros(len(sent_ev), np.float32)]
                        )
                    if self.verbose:
                        tag = f", chunk {k + 1}/{n_chunks}" if n_chunks > 1 else ""
                        print(f"\n=== TX event {i + 1}/{n_ev}{tag} ===")
                    t_ev = time.perf_counter()
                    rf_i, coords_i = self.pulse_echo_rf(
                        pts_k, amp_k, downsampling=downsampling
                    )
                    dt_ev = time.perf_counter() - t_ev  # this event's sim wall time
                    n_done_run += 1
                    if n_done_run == 2:  # the 1st event also paid the numba JIT compile
                        long_run = _announce_eta(dt_ev, n_todo, "TX events", n_done=2)
                    elif long_run and not self.verbose:
                        print(f"  TX event {n_done_run}/{n_todo} done", flush=True)
                    if self.verbose:
                        tag = f", chunk {k + 1}/{n_chunks}" if n_chunks > 1 else ""
                        print(f"    TX event {i + 1}/{n_ev}{tag}: {dt_ev:.2f} s")
                    if coords_out is None:
                        n_rx, nt = rf_i.shape
                        est = n_ev * n_rx * nt * 4
                        if est > _SIZE_WARN_BYTES and dataset is None:
                            warnings.warn(
                                f"sequence_rf output is ~{est / 1024**3:.1f} GiB "
                                f"({n_ev}×{n_rx}×{nt}); pass downsampling= to "
                                "shrink it.",
                                UserWarning,
                                stacklevel=2,
                            )
                        coords_out = coords_i
                    if dataset is not None:
                        dataset.write_event(
                            first + k,
                            rf_i,
                            coords_i["t0"],
                            coords_i["dt"],
                            duration_s=round(dt_ev, 2),
                            tx_event=i,
                            chunk=k,
                            pulse_center_lag_s=coords_i["pulse_center_lag_s"],
                        )
                    else:
                        results.append(rf_i)
                        t0_events.append(coords_i["t0"])
        finally:
            self.tx.delays = orig_delays
            self.tx.apodization = orig_apod
            self._refresh_sub_elem_attributes()

        if dataset is not None:
            return dataset.load_all()

        max_nt = max(r.shape[1] for r in results)
        n_rx = results[0].shape[0]
        rf_all = np.zeros((n_ev, n_rx, max_nt), dtype=np.float32)
        for i, r in enumerate(results):
            rf_all[i, :, : r.shape[1]] = r
        assert coords_out is not None
        coords_out["t0_per_event"] = np.asarray(t0_events, dtype=np.float64)
        return rf_all, coords_out

    def _checkpointed_pulse_echo(
        self,
        scatterer_positions_mm,
        amplitudes,
        *,
        per_scatterer,
        downsampling,
        out_path,
        checkpoint_chunks,
    ):
        """Checkpointed single-shot pulse-echo = a one-event sequence.

        Backend for ``pulse_echo_rf(out_path=...)``: the current TX
        delays/apodization become an explicit event so the dataset fingerprint
        captures the focus state (``sequence_rf`` fingerprints its events; bare
        transducer state would go unchecked and a resume could silently mix
        two different focus settings).
        """
        if per_scatterer:
            raise ValueError(
                "per_scatterer=True cannot be checkpointed — the PSF is "
                "per point, there is nothing to sum in chunks."
            )
        event = {
            "delays": np.asarray(self.tx.delays, dtype=np.float32).copy(),
            "apodization": np.asarray(self.tx.apodization, dtype=np.float32).copy(),
        }
        rf, coords = self.sequence_rf(
            scatterer_positions_mm,
            amplitudes,
            [event],
            downsampling=downsampling,
            out_path=out_path,
            checkpoint_chunks=checkpoint_chunks,
        )
        return rf[0], {"t0": float(coords["t0"]), "dt": float(coords["dt"])}

    def _open_sequence_dataset(
        self,
        out_path,
        scatterer_positions_mm,
        amplitudes,
        tx_events,
        downsampling,
        checkpoint_chunks=1,
    ):
        """Open/create the checkpoint folder for ``sequence_rf``.

        The fingerprint covers everything that determines the RF: each probe's
        patch geometry (centres, sizes, orientations — so pitch, subdivision,
        lens curvature and pose), impulse response and elevation-lens sag; the
        medium (c, rho, attenuation); sampling, excitation, scatterer cloud and
        the per-event delays/apodization. Any bit-level
        change in these makes the resume refuse, so a checkpoint can never be
        silently continued with different physics. The chunk count is part of
        the fingerprint too (chunk files are indexed by it), but only when
        chunking is on, so unchunked datasets keep their original fingerprint.
        """
        from esdiva.io import RFDataset

        config = {
            "tx": repr(self.tx),
            "rx": repr(self.rx),
            "tx_geometry": self._probe_fingerprint("tx"),
            "rx_geometry": self._probe_fingerprint("rx"),
            "fs": float(self.fs),
            "c": float(self.c),
            "rho": float(self.rho),
            "alpha0": None if self.alpha0 is None else float(self.alpha0),
            "freq_power": float(self.freq_power),
            "downsampling": downsampling,
            "excitation": None
            if self.excitation is None
            else np.asarray(self.excitation),
            "scatterer_positions_mm": np.asarray(scatterer_positions_mm),
            "amplitudes": None if amplitudes is None else np.asarray(amplitudes),
            "tx_events": [
                {k: np.asarray(v) for k, v in ev.items()} for ev in tx_events
            ],
        }
        meta = {
            "n_events": len(tx_events) * checkpoint_chunks,
            "fs": float(self.fs),
            "c": float(self.c),
        }
        if checkpoint_chunks > 1:
            config["checkpoint_chunks"] = checkpoint_chunks
            meta["checkpoint_chunks"] = checkpoint_chunks
        # Folders written before geometry/IR/medium were fingerprinted stay
        # resumable: compare only the keys they stored, and say what is unchecked.
        contents = Path(out_path) / "contents.json"
        if contents.exists():
            stored = json.loads(contents.read_text()).get("fingerprint", {})
            if "tx_geometry.centers" not in stored:
                for key in _FINGERPRINT_ADDED_KEYS:
                    config.pop(key)
                warnings.warn(
                    f"{out_path} predates the probe-geometry fingerprint: resuming "
                    "without checking patch geometry, impulse responses, lens sag, "
                    "rho or attenuation. Make sure they match the original run.",
                    UserWarning,
                    stacklevel=3,
                )
        return RFDataset(out_path, config, meta=meta)

    def _probe_fingerprint(self, side):
        """Arrays of one aperture (``"tx"``/``"rx"``) that shape its SIR and pulse.

        Uses the simulator's patch snapshot (what the kernels actually read), not
        the transducer object, plus the impulse response, the lens sag that shifts
        ``t0`` and any patch weighting. Delays and apodization are left out: the TX
        events carry them.
        """
        probe = getattr(self, side)
        ir = probe.impulse_response
        fingerprint = {
            "centers": np.asarray(getattr(self, f"_{side}_centers")),
            "wx": np.asarray(getattr(self, f"_{side}_wx")),
            "wy": np.asarray(getattr(self, f"_{side}_wy")),
            "eu": getattr(self, f"_{side}_eu"),
            "ev": getattr(self, f"_{side}_ev"),
            "impulse_response": None if ir is None else np.asarray(ir),
            "elevation_lens_sag": float(probe.elevation_lens_sag),
        }
        # Only a non-uniform patch weighting is recorded, so folders written before
        # `patch_apodization` existed keep the same fingerprint and still resume.
        patch_w = np.asarray(getattr(probe, "patch_apodization", 1.0))
        if np.any(patch_w != 1.0):
            fingerprint["patch_apodization"] = patch_w
        return fingerprint

    def _grid_sentinels_mm(self, pos_mm):
        """Four zero-amplitude points that pin the pulse-echo time grid.

        The RF time window is sized from the min/max patch-centre-to-scatterer
        distance of the simulated point set, so two different chunks of one
        phantom would get slightly different (non-sample-aligned) windows and
        their partial RFs could not be summed. Adding to EVERY chunk one point
        0.2 mm nearer than the nearest scatterer and one 0.2 mm farther than
        the farthest (for the TX and the RX aperture) forces one common window;
        with zero scattering amplitude they contribute nothing to the physics.

        Parameters
        ----------
        pos_mm : (N_scat, 3) numpy.ndarray
            Full scatterer cloud in mm.

        Returns
        -------
        (4, 3) numpy.ndarray
            Sentinel positions in mm.
        """
        pts = np.asarray(pos_mm, dtype=np.float64) * 1e-3
        out = []
        for centers in (self._tx_centers, self._rx_centers):
            c = np.asarray(centers, dtype=np.float64)
            c2 = np.einsum("ij,ij->i", c, c)
            best = (np.inf, 0, 0)
            worst = (-np.inf, 0, 0)
            # Chunked |p − c|² = |p|² + |c|² − 2 p·cᵀ keeps memory bounded.
            for s in range(0, pts.shape[0], 8192):
                p = pts[s : s + 8192]
                d2 = (
                    np.einsum("ij,ij->i", p, p)[:, None] + c2[None, :] - 2.0 * (p @ c.T)
                )
                ip, ic = np.unravel_index(np.argmin(d2), d2.shape)
                if d2[ip, ic] < best[0]:
                    best = (d2[ip, ic], s + ip, ic)
                ip, ic = np.unravel_index(np.argmax(d2), d2.shape)
                if d2[ip, ic] > worst[0]:
                    worst = (d2[ip, ic], s + ip, ic)
            for (d2v, ip, ic), push in ((best, -0.2e-3), (worst, +0.2e-3)):
                p, cc = pts[ip], c[ic]
                d = max(np.sqrt(max(d2v, 0.0)), 1e-9)
                # Move past the extreme point along the centre→point line.
                out.append(cc + (p - cc) * (d + push) / d)
        return np.asarray(out) * 1e3

    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_tx_groups(tx_groups, n_el):
        """Build the list of TX element-index groups for synthetic_aperture_rf."""
        if tx_groups == "element":
            return [[e] for e in range(n_el)]
        if isinstance(tx_groups, int):
            return [
                list(range(i, min(i + tx_groups, n_el)))
                for i in range(0, n_el, tx_groups)
            ]
        return [list(g) for g in tx_groups]

    def synthetic_aperture_rf(
        self,
        scatterer_positions_mm,
        amplitudes=None,
        *,
        tx_groups="element",
        decimation=10,
        out_path=None,
        countdown=True,
        checkpoint_chunks=1,
    ):
        """Synthetic-aperture RF: each TX element/group fires alone, all RX record.

        Canonical diverging-wave emission basis for matrix imaging: every group
        fires FLAT (zero delay, unit apodization) — this OVERRIDES any TX delays/
        apodization set on the transducer. ``tx_groups="element"`` is full FMC
        (= Field II ``calc_scat_all``); ``int N`` uses N-element sub-apertures;
        a ``list[list[int]]`` gives custom groups.

        Each group is one TX event of ``sequence_rf``, so it shares that
        method's checkpointing: with ``out_path`` every group (or scatterer
        chunk, with ``checkpoint_chunks``) lands on disk the moment it
        finishes, a re-run resumes at the first missing file, and a changed
        setup refuses. Output ``Ntx_grp·Erx·Nt`` can be huge, hence the
        anti-aliased decimation (default 10×); a 10 s countdown precedes an
        in-RAM run so it can be aborted (a checkpointed run is always
        interruptible, so it starts straight away).

        Parameters
        ----------
        scatterer_positions_mm : (N_scat, 3) or (N_groups, N_scat, 3) numpy.ndarray
            Scatterer positions in mm. A 3-D array gives each transmit group its
            own cloud: an FMC acquisition fires its groups one after another, so
            a medium that moves meanwhile is seen at a different position by
            each group — the motion artefact of a slow full-matrix capture. Its
            first axis must match the number of groups.
        amplitudes : (N_scat,) or (N_groups, N_scat) numpy.ndarray or None, default None
            Scattering coefficient at each position, fixed or per transmit
            group. None defaults to ones.
        tx_groups : str or int or list[list[int]], default "element"
            Transmit grouping: ``"element"`` fires each element alone (full
            FMC), ``int N`` fires N-element sub-apertures, ``list[list[int]]``
            fires custom element groups.
        decimation : int, default 10
            Anti-aliased time decimation factor.
        out_path : str or pathlib.Path or None, default None
            Checkpoint folder (an ``RFDataset``, created if missing): one
            compressed file per group, crash-safe and resumable.
        countdown : bool, default True
            Print a 10 s abortable countdown before an in-RAM computation
            (skipped if stdout is not a TTY or ``out_path`` is given).
        checkpoint_chunks : int, default 1
            Scatterer chunks checkpointed per group (requires ``out_path``);
            a crash then costs at most one chunk of one group.

        Returns
        -------
        rf : (Ntx_grp, Erx, Nt) numpy.ndarray
            Per-group, per-receive-element RF.
        coords : dict
            ``"t0"``/``"dt"`` of the decimated time axis (plus
            ``"t0_per_event"``, identical for all groups — they all fire flat).
        """
        n_el = int(self.tx.delays.shape[0])
        groups = self._resolve_tx_groups(tx_groups, n_el)
        events = []
        for g in groups:
            apod = np.zeros(n_el, dtype=np.float32)
            apod[list(g)] = 1.0
            events.append(
                {"delays": np.zeros(n_el, dtype=np.float32), "apodization": apod}
            )

        if out_path is None:
            # RAM-size estimate before committing: the pulse-echo window length
            # comes from the min/max patch↔scatterer travel times (same grid
            # for every group — all fire flat). A moving cloud shifts that
            # window by a fraction of the flow displacement, far below the
            # precision an allocation estimate needs, so the first cloud serves.
            pos_est = scatterer_positions_mm
            if not isinstance(pos_est, dict) and np.ndim(pos_est) == 3:
                pos_est = np.asarray(pos_est)[0]
            points_m, _ = self._validate_scatterer_inputs(pos_est, None)
            *_, tx_T = self._oneway_time_grid(points_m, "tx")
            *_, rx_T = self._oneway_time_grid(points_m, "rx")
            nt_dec = -(-(tx_T + rx_T - 1) // max(int(decimation), 1))  # ceil
            est = len(groups) * int(self.rx.delays.shape[0]) * nt_dec * 4
            _countdown(est, "synthetic_aperture_rf", countdown)

        return self.sequence_rf(
            scatterer_positions_mm,
            amplitudes,
            events,
            downsampling=decimation,
            out_path=out_path,
            checkpoint_chunks=checkpoint_chunks,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _apply_focus_apod(trans, focus, FoverD, apodization_type):
        """Set focusing delays + apodization on ``trans`` from ``focus`` (mm)."""
        trans.compute_delays(focus_mm=focus)
        if apodization_type is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                trans.compute_apodization(
                    focus_mm=focus,
                    FoverD=2.0 if FoverD is None else FoverD,
                    apodization_type=apodization_type,
                )
        else:
            trans.apodization = np.ones(trans.n_elements, dtype=np.float32)

    def scan_focusline(
        self,
        focus_mm,
        scatterer_positions_mm,
        amplitudes=None,
        *,
        FoverD=None,
        apodization_type=None,
        rx_FoverD=None,
        rx_apodization_type=None,
        output="envelope",
        downsampling=None,
    ):
        """One conventional focused scan line (Field II ``calc_scat`` match).

        Recomputes the TX **and** RX focus + apodization FROM ``focus_mm`` (reusing
        each transducer's ``compute_delays`` / ``compute_apodization``), then
        beamforms ON RECEIVE INSIDE THE SIR KERNEL via ``_compute_rf_inner``
        (``focused_sum=True``): every RX patch carries its focusing delay +
        apodization and the kernel sums them into one line — exactly Field II
        ``calc_scat``'s internal receive beamforming. Against per-element RF
        beamformed afterwards (`DAS`), it is ~``E_rx``×
        cheaper (one FFT pair, no per-channel loop) and applies the receive focus at
        corner-time resolution (no sample-interpolation loss). Loop ``focus_mm``
        externally to build a B-mode, e.g. ``img[i] = sim.scan_focusline(...)[0]``.

        By default the RX aperture **mirrors** the TX focus + apodization (the usual
        focused-imaging case, and what Field II's ``sesr.m`` does: identical
        ``xdc_apodization`` on emit and receive). Pass ``rx_FoverD`` /
        ``rx_apodization_type`` to give the receive aperture a different profile.

        Parameters
        ----------
        focus_mm : (3,) array_like
            Focal point ``[x, y, z]`` in mm (the per-line looped variable).
        scatterer_positions_mm : (N_scat, 3) numpy.ndarray
            Scatterer positions in mm.
        amplitudes : (N_scat,) numpy.ndarray or None, default None
            Scattering coefficient at each position. None defaults to ones.
        FoverD : float or None, default None
            TX F-number for the active aperture. Used only when
            ``apodization_type`` is set (defaults to 2.0 there if None).
        apodization_type : str or None, default None
            TX apodization: ``"hanning"`` / ``"rect"`` (F/D=1) / ``"gaussian"`` /
            custom. None → uniform full aperture (no taper).
        rx_FoverD : float or None, default None
            RX F-number. None → mirror ``FoverD`` (identical TX/RX aperture).
        rx_apodization_type : str or None, default None
            RX apodization type. None → mirror ``apodization_type``.
        output : {"envelope", "rf"}, default "envelope"
            Return the Hilbert envelope (default) or the raw beamformed RF line.
        downsampling : int or None, default None
            Anti-aliased time decimation factor.

        Returns
        -------
        out : (Nt,) numpy.ndarray
            Envelope (or RF line) of the beamformed scan line at lateral focus[0].
        coords : dict
            ``"t0"``/``"dt"`` of the line's time axis (beam-axis referenced).
        """
        focus = [float(v) for v in focus_mm]
        mirror_rx = rx_FoverD is None and rx_apodization_type is None
        orig = (
            self.tx.delays.copy(),
            self.tx.apodization.copy(),
            self.rx.delays.copy(),
            self.rx.apodization.copy(),
        )
        try:
            self._apply_focus_apod(self.tx, focus, FoverD, apodization_type)
            # RX mirrors TX by default; otherwise build its own profile.
            self.rx.compute_delays(focus_mm=focus)
            if mirror_rx:
                self.rx.apodization = np.asarray(
                    self.tx.apodization, dtype=np.float32
                ).copy()
            else:
                self._apply_focus_apod(
                    self.rx,
                    focus,
                    FoverD if rx_FoverD is None else rx_FoverD,
                    apodization_type
                    if rx_apodization_type is None
                    else rx_apodization_type,
                )
            self._refresh_sub_elem_attributes()
            pts_m, amps = self._validate_scatterer_inputs(
                scatterer_positions_mm, amplitudes
            )
            rf, coords = self._compute_rf_inner(
                pts_m, amps, downsampling=downsampling, focused_sum=True
            )
            line = rf[0]
        finally:
            (
                self.tx.delays,
                self.tx.apodization,
                self.rx.delays,
                self.rx.apodization,
            ) = orig
            self._refresh_sub_elem_attributes()

        if output == "rf":
            return line.astype(np.float32), coords
        return np.abs(hilbert(line.astype(np.float64))).astype(np.float32), coords
