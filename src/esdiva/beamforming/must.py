"""Translate eSDIva parameters into those of MUST (https://www.biomecardio.com/MUST/).

Since MUST, and its Python port PyMUST, is a good alternative and its beamforming builds
on years of research and experience, this module translates eSDIva's parameters into
the way MUST handles them.
"""

import numpy as np


def must_param(
    probe, coords: dict, event: dict, *, c: float = 1540.0
) -> tuple[dict, float]:
    """MUST `param` fields describing one eSDIva transmit event, and the depth offset.

    MUST describes a linear or convex array by its pitch, element count, width and
    radius, and a transmit by the delays of its elements; the receive clock is `fs`
    and `t0`. Fill a MUST/PyMUST `param` with the returned fields and pass the event's
    channel data as `SIG = rf[e].T` (time along rows, one column per element), e.g.
    in PyMUST::

        param = pymust.utils.Param()
        param.update(fields)
        M = pymust.dasmtx(SIG, x, z + z_shift, param.TXdelay, param)

    Two conventions differ and are converted here. Times: element k fires at
    `delays_k − max(delays)` on eSDIva's clock, against which `coords["t0"]` makes an
    echo peak at its round-trip time; that is MUST's `TXdelay` and `t0`. Geometry:
    MUST places a convex array's chord (the line joining its end elements) at z = 0,
    eSDIva its centre element; a pixel at depth z in eSDIva is at `z + z_shift` in
    MUST (0 for a linear array). The pitch of a convex array is the arc length in
    eSDIva and the chord between neighbours in MUST.

    Parameters
    ----------
    probe : LinearArrayTransducer or ConvexArrayTransducer
        The array that transmitted and received.
    coords : dict
        Timing of the channel data: `"dt"`, `"t0"` or `"t0_per_event"`, and `"f_demod"`
        for IQ (from `RF2IQ`, MUST's `fc`); otherwise the probe's centre frequency.
    event : dict
        The event as fed to `sequence_rf`: `"delays"` (s). When `coords` holds
        `"t0_per_event"`, add `"index"`, the position of the event in the sequence.
    c : float, default: 1540.0
        Speed of sound (m/s).

    Returns
    -------
    fields : dict
        MUST `param` fields, SI units: `fs`, `fc`, `c`, `pitch`, `width`, `kerf`,
        `Nelements`, `radius` (inf for a linear array), `t0` and `TXdelay` (1, E).
    z_shift : float
        Depth offset (m) from eSDIva's frame to MUST's.

    Raises
    ------
    ValueError
        If the probe is not a linear or convex array with its elements along x
        (MUST's frame; a rotated array such as `rca.rows` is refused).
    """
    kind = getattr(probe, "type", None)
    if kind not in ("linear", "convex") or np.ptp(probe.element_centers[:, 1]) > 1e-9:
        raise ValueError(
            f"MUST's dasmtx describes linear and convex arrays only, got {kind!r}."
        )
    n = int(probe.n_elements)
    pitch = float(probe.pitch)
    radius = float(probe.R) if kind == "convex" else np.inf
    z_shift = 0.0
    if kind == "convex":
        pitch = 2 * radius * np.sin(pitch / (2 * radius))  # Arc length -> chord.
        # MUST's chord is at z = 0: the end elements sit radius·(1 − cos(half angle))
        # above the centre element.
        half_angle = (n - 1) * np.arcsin(pitch / (2 * radius))
        z_shift = radius * (1 - np.cos(half_angle))
    delays = np.asarray(event.get("delays", np.zeros(n)), dtype=np.float64)
    if "t0_per_event" in coords:
        t0 = float(np.asarray(coords["t0_per_event"])[int(event.get("index", 0))])
    else:
        t0 = float(coords["t0"])
    fields = {
        "fs": 1.0 / float(coords["dt"]),
        "fc": float(coords.get("f_demod", probe.fc)),
        "c": float(c),
        "pitch": pitch,
        "width": float(probe.elem_width),
        "kerf": pitch - float(probe.elem_width),
        "Nelements": n,
        "radius": radius,
        "t0": np.float64(t0),  # A NumPy scalar: PyMUST reshapes it.
        "TXdelay": (delays - delays.max()).reshape(1, -1),
    }
    return fields, float(z_shift)
