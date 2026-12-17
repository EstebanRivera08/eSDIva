"""Shared base for the acoustic simulators (`Emission`, `Reception`, `ReceptionConventional`).

`SimulationBase` holds the small amount of state and plumbing that emission and
reception genuinely share — the medium parameters (speed of sound, density,
sampling rate, attenuation), the runtime ``set()`` validation, the excitation
resolution, and the per-element patch grouping — so neither side re-implements it.

It deliberately does NOT share any physics: the emitted-pressure chain
(``ρ₀ · dv/dt ⊛ h``) and the pulse-echo chain (``v_pe ⊛ h_tx ⊛ h_rx``, with the
four integrations ``I⁴``) live entirely in the respective subclasses, so each
acoustic derivation can be read in one file.
"""

import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import numpy as np

from esdiva.utilities.helper_functions import compute_sub_elem_attributes


class SimulationBase:
    """Medium state + runtime config shared by every simulator.

    Subclasses set ``tx`` (and, for reception, ``rx``), provide a ``_SETTABLE``
    map and a ``_refresh_sub_elem_attributes`` method, and implement their own
    physics core. Everything here is medium bookkeeping and array plumbing.
    """

    if TYPE_CHECKING:
        tx: Any
        excitation: Any
        _SETTABLE: dict

    # ------------------------------------------------------------------
    # Runtime parameter update (shared validation core)
    # ------------------------------------------------------------------

    def _apply_settable(self, name: str, value) -> None:
        """Validate ``value`` against ``_SETTABLE[name]`` and assign it.

        The shared tail of every ``set()``: checks the name is known and the
        type matches, casts an excitation to float32, and stores the attribute.
        Subclasses handle their structural keys (``"transducer"``/``"tx"``/
        ``"rx"``) first, then delegate the plain parameters here.

        Raises
        ------
        ValueError
            If ``name`` is not a recognised parameter.
        TypeError
            If ``value`` has the wrong type for ``name``.
        """
        if name not in self._SETTABLE:
            raise ValueError(
                f"Unknown parameter '{name}'. Valid: {list(self._SETTABLE)}"
            )
        expected = self._SETTABLE[name][0]
        if not isinstance(value, expected):
            raise TypeError(f"'{name}' expects {expected}, got {type(value)}")
        if name == "excitation" and value is not None:
            value = np.asarray(value, dtype=np.float32)
        setattr(self, name, value)

    @contextmanager
    def _timer(self, key):
        """Add the wall-clock time of the enclosed block to ``self.time_log[key]``."""
        if not hasattr(self, "time_log"):
            self.time_log = {}
        t = time.perf_counter()
        try:
            yield
        finally:
            self.time_log[key] = self.time_log.get(key, 0.0) + (time.perf_counter() - t)

    @staticmethod
    def _patch_arrays(probe):
        """Per-patch arrays the SIR kernels read, from one transducer.

        Returns centres (m), weights (element apodization × patch apodization),
        delays (s), patch count M, widths wx and wy (m), owning element, and the two
        in-plane unit tangents eu, ev of each patch (float32).
        """
        centers, apod, delays, m, wx, wy, el = compute_sub_elem_attributes(probe)
        frames = probe.sub_patch_frames
        eu = np.asarray(frames["tangents_u"], dtype=np.float32)
        ev = np.asarray(frames["tangents_v"], dtype=np.float32)
        return centers, apod, delays, m, wx, wy, el, eu, ev

    # ------------------------------------------------------------------
    # Excitation resolution
    # ------------------------------------------------------------------

    def _resolve_excitation(self):
        """Effective excitation pulse: ``self.excitation`` else ``tx.excitation``.

        Returns a float32 array or None. A global pulse is ``(L,)``; a
        per-transmit-element pulse is ``(L, E)`` (one column per element) and is
        preserved as 2-D — only a transducer-stored 1-D pulse is ravelled.
        """
        exc = self.excitation
        if exc is None:
            tx_exc = getattr(self.tx, "excitation", None)
            if tx_exc is not None:
                tx_exc = np.asarray(tx_exc, dtype=np.float32)
                exc = tx_exc.ravel() if tx_exc.ndim == 1 else tx_exc
        return exc

    @staticmethod
    def _snap_to_lattice(t0_nat, t0_global, dt):
        """Align one depth bin's time grid with the shared global time axis.

        All depth bins must land on ONE common time axis (origin ``t0_global``, step
        ``dt``), but a bin's natural start ``t0_nat`` generally falls between two of its
        samples. This rounds ``t0_nat`` DOWN to the nearest sample of the shared axis.
        Time-domain paths build the bin's grid from ``t0_snap``; a spectral path can
        instead reference its phase to ``t0_snap`` (or apply ``shift`` as a phase ramp).

        Returns
        -------
        n0 : int
            Integer sample index of the snapped start on the shared axis.
        t0_snap : float
            Snapped start time, ``t0_global + n0·dt`` (s).
        shift : float
            Sub-sample remainder ``t0_nat − t0_snap``, in ``[0, dt)`` (s).
        """
        n0 = int(np.floor((t0_nat - t0_global) / dt))
        t0_snap = t0_global + n0 * dt
        return n0, t0_snap, t0_nat - t0_snap

    @staticmethod
    def _require_rigid(*transducers):
        """Refuse ``baffle="soft"`` in a core that models the rigid baffle only."""
        if any(getattr(t, "baffle", "rigid") == "soft" for t in transducers):
            raise NotImplementedError(
                "This core models a rigid baffle only; use Reception or Emission for "
                "baffle='soft'."
            )

    # ------------------------------------------------------------------
    # Per-element patch grouping
    # ------------------------------------------------------------------

    @staticmethod
    def _group_patches_by_element(n_elements, sub_el_idx, arrays):
        """Split flat per-patch arrays into one tuple per element.

        ``arrays`` is the 7-tuple ``(centers, wx, wy, apod, delays, eu, ev)`` of
        per-patch quantities; this returns a list of ``n_elements`` such tuples,
        each holding only the patches belonging to that element (``sub_el_idx == e``).
        Used to compute one element's SIR at a time (per-element excitation,
        per-element attenuation, raw per-channel RF).
        """
        # One stable sort instead of one mask per element: O(M log M), not O(E·M).
        order = np.argsort(sub_el_idx, kind="stable")
        bounds = np.searchsorted(sub_el_idx[order], np.arange(n_elements + 1))
        sorted_arrays = [a[order] for a in arrays]
        return [
            tuple(a[bounds[e] : bounds[e + 1]] for a in sorted_arrays)
            for e in range(n_elements)
        ]
