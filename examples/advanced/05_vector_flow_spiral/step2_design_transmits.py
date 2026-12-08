"""
Step 2: design the transmits on paper, before simulating anything.

Four questions decide the transmit sequence of a vector-flow study.

1. How many emissions per frame? Every emission waits for the deepest echo, so the
   emission rate is capped (10 kHz here). N emissions per frame divide it:
   Doppler PRF = PRF_emission / N. The Doppler PRF sets the top of the speeds we can
   measure, the Nyquist velocity c PRF / (4 f): faster blood turns the echo phase by
   more than half a cycle per frame and wraps. The clutter filter sets the bottom: it
   removes the still tissue by subtracting the mean of the packet's frames, and with
   it any blood whose phase turns slower than about PRF / (2 x frames).
2. From where? One transmit-receive pair measures one projection of the velocity,
   v . (a_tx + a_rx) / 2, with a_tx and a_rx the unit vectors from the source and from
   the receiver to the blood. Sources spread over the probe tilt a_tx, so they add
   angles. But a cap's beam only covers about +-33 degrees, a disc of radius
   50 mm x tan 33 deg = 32 mm at the vessel: we put the caps on rings at 1/2 and 3/4
   of that radius.
3. Fired how? Coherently compounded into one image (the caps' signals add: more SNR, one angle), one
   by one (one angle per cap, each at single-cap SNR), or Hadamard-coded (Tiran et al.,
   Phys. Med. Biol. 2015): every cap fires at every emission with a +1 or -1 sign, and
   the single-cap images are decoded afterwards. That gives one angle per cap AND
   sqrt(n) more SNR, as long as the blood barely moves during the n emissions.
4. Could caps fire together, as one bigger source? The group is delayed so its waves
   seem to leave from one point behind it. Each cap still sends its own spherical
   wave, which matches that point's wave only along the cap's own ray, so the
   beamformer, which assumes one source, places echoes too deep elsewhere. The figure
   images a point with one cap, and with 2 and 4 caps fired together.

Three designs come out of this, simulated in step 3.

    uv run examples/advanced/05_vector_flow_spiral/step2_design_transmits.py
"""

# %% Setup.
from typing import NamedTuple

import numpy as np
from scipy.linalg import hadamard
from scipy.signal import hilbert

from settings import PACKET
from step1_probe_and_phantom import (
    APERTURE_RADIUS_MM,
    CAP_BEAM_HALF_ANGLE_DEG,
    FLOW_DIRECTION,
    PEAK_VELOCITY,
    PRF_EMISSION,
    VESSEL_CENTER_MM,
    VIRTUAL_SOURCE_DEPTH_MM,
    C,
    beamform,
    central_caps,
    diverging_transmits,
    listening_probe,
    make_simulator,
    spiral_positions,
)

ECHO_FREQUENCY_HZ = (
    0.68e6  # measured on the beamformed echo (step 4), not the 1 MHz drive
)
BEAM_RADIUS_MM = VESSEL_CENTER_MM[2] * np.tan(np.deg2rad(CAP_BEAM_HALF_ANGLE_DEG))
positions = spiral_positions()


# %% Where the transmit caps go, and the designs.
def caps_on_ring(count, radius_mm, rotation_deg=0.0):
    """The caps nearest to `count` points spread evenly on a ring; never one cap twice."""
    chosen = []
    for angle in np.deg2rad(rotation_deg) + 2 * np.pi * np.arange(count) / count:
        target = radius_mm * np.array([np.cos(angle), np.sin(angle)])
        distance = np.linalg.norm(positions[:, :2] - target, axis=-1)
        distance[chosen] = np.inf
        chosen.append(distance.argmin())
    return np.array(chosen)


class Design(NamedTuple):
    caps: np.ndarray
    coded: bool  # Hadamard-coded firing
    frames: int  # Doppler packet
    folder: str  # where step 3 saves its RF


DESIGNS = {
    "4 central caps": Design(central_caps(positions), False, PACKET, "RF_4_central"),
    "8 caps on two rings": Design(
        np.concatenate(
            [
                caps_on_ring(4, BEAM_RADIUS_MM / 2),
                caps_on_ring(4, 0.75 * BEAM_RADIUS_MM, rotation_deg=45),
            ]
        ),
        True,
        PACKET,
        "RF_8_at_two_rings_Hadamard",
    ),
    "16 caps on two rings": Design(
        np.concatenate(
            [
                caps_on_ring(8, BEAM_RADIUS_MM / 2),
                caps_on_ring(8, 0.75 * BEAM_RADIUS_MM, rotation_deg=22.5),
            ]
        ),
        True,
        2 * PACKET,  # design 7 of step 5 uses all of it, the others the first PACKET
        f"RF_16_caps_Hadamard_{2 * PACKET}_frames",
    ),
}


# %% Hadamard coding: every cap fires every emission, with a sign.
def hadamard_coded(events):
    """The same caps, all fired at every emission, signs from one Hadamard row each.

    n caps take n emissions per frame, as when fired one by one, but each emission
    carries n caps of energy. n must be a power of 2.
    """
    return [
        {
            "delays": sum(e["delays"] for e in events),
            "apodization": sum(s * e["apodization"] for s, e in zip(code, events)),
        }
        for code in hadamard(len(events))
    ]


def decode(coded_rf, n):
    """Back to one cap per emission, frame by frame: H^-1 = H^T / n.

    Echoes add in phase over the n rows and receiver noise does not, so each decoded
    image has sqrt(n) more SNR than one cap fired alone.
    """
    frames = coded_rf.reshape(-1, n, *coded_rf.shape[1:])
    decoded = np.einsum("ij,fi...->fj...", hadamard(n), frames) / n
    return decoded.reshape(coded_rf.shape).astype(np.float32)


# %% Which speeds a design can measure.
def velocity_window(prf_doppler, frames=PACKET):
    """Lowest and highest projected speed (m/s) one design can measure.

    Bottom: where subtracting the mean of `frames` frames passes half the power of a
    slow-time tone (found numerically). Top: the Nyquist velocity.
    """
    shifts = np.linspace(0, 0.5, 2001)  # Doppler shift / PRF
    tones = np.exp(2j * np.pi * np.outer(np.arange(frames), shifts))
    passed = np.mean(np.abs(tones - tones.mean(axis=0)) ** 2, axis=0)
    cutoff = shifts[np.argmax(passed >= 0.5)]
    return (
        C * cutoff * prf_doppler / (2 * ECHO_FREQUENCY_HZ),
        C * prf_doppler / (4 * ECHO_FREQUENCY_HZ),
    )


def paper_projections(caps):
    """|v . (a_tx + a_rx) / 2| at the vessel centre, core speeds 0.25-0.5 m/s, for every
    cap and five receivers: the probe centre and four petal centres (about 0.7 of the
    aperture radius out)."""
    receivers = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]]) * 0.7
    receivers = np.column_stack([APERTURE_RADIUS_MM * receivers, np.zeros(5)])
    sources = positions[caps] + [0, 0, VIRTUAL_SOURCE_DEPTH_MM]
    a_tx = VESSEL_CENTER_MM - sources
    a_rx = VESSEL_CENTER_MM - receivers
    a_tx /= np.linalg.norm(a_tx, axis=-1, keepdims=True)
    a_rx /= np.linalg.norm(a_rx, axis=-1, keepdims=True)
    direction = (a_tx[:, None] + a_rx[None]) / 2
    return (
        np.abs(direction @ FLOW_DIRECTION).ravel()[:, None] * [0.5, 1] * PEAK_VELOCITY
    )


# %% Can caps fire together? Image one point.
def point_image(events):
    """Envelope (x, z) in the y = 0 plane of a point at 50 mm imaged with `events`,
    with its x and z axes (mm)."""
    point = np.array([[0.0, 0.0, 50.0]], np.float32)
    rf, coords = make_simulator(positions).sequence_rf(point, [1.0], events)
    grid = {"x_extent": [-8, 8], "y_extent": [-0.25, 0.25], "z_extent": [44, 58]}
    grid |= {"dx": 0.2, "dy": 0.5, "dz": 0.05}
    volume, axes = beamform(rf, coords, events, listening_probe(positions), grid)
    return axes["x_mm"], axes["z_mm"], np.abs(hilbert(volume, axis=-1)).max(axis=1)


def fired_together(group):
    """One emission from a group of caps, delayed to diverge from one point V behind
    them: cap i fires |VS_i - V| / c late (VS_i its own virtual source)."""
    sources = positions[group] + [0, 0, VIRTUAL_SOURCE_DEPTH_MM]
    source = sources.mean(axis=0) + [0, 0, VIRTUAL_SOURCE_DEPTH_MM]
    delays = np.zeros(len(positions), np.float32)
    delays[group] = 1e-3 * np.linalg.norm(sources - source, axis=-1) / C  # mm -> s
    apodization = np.zeros(len(positions), np.float32)
    apodization[group] = 1.0
    return [{"delays": delays, "apodization": apodization, "virtual_source_mm": source}]


# %% Run: the speed windows and the point images.
if __name__ == "__main__":
    from helpers import save, step2_figure

    print("emissions | Doppler PRF | Nyquist  | 8-frame packet")
    for n in (1, 4, 8, 16):
        prf = PRF_EMISSION / n
        print(
            f"{n:9d} | {prf / 1e3:7.2f} kHz | {C * prf / (4 * ECHO_FREQUENCY_HZ):4.2f} m/s"
            f" | {PACKET / prf * 1e3:5.1f} ms"
        )

    windows = {"rings": [BEAM_RADIUS_MM / 2, 0.75 * BEAM_RADIUS_MM]}
    speeds = {}
    for name, design in DESIGNS.items():
        windows[name] = velocity_window(PRF_EMISSION / len(design.caps))
        speeds[name] = paper_projections(design.caps).ravel()
        low, high = windows[name]
        print(f"{name}: measures {low:.2f} to {high:.2f} m/s along one projection")

    pair = [DESIGNS["16 caps on two rings"].caps[k] for k in (0, 8)]
    inner, outer = (
        caps_on_ring(16, BEAM_RADIUS_MM / 2),
        caps_on_ring(16, 0.75 * BEAM_RADIUS_MM, rotation_deg=11.25),
    )
    point_images = {
        "1 cap": point_image(diverging_transmits(positions, pair[:1])),
        "2 caps fired together": point_image(fired_together(pair)),
        "4 caps fired together": point_image(
            fired_together([inner[0], inner[1], outer[0], outer[1]])
        ),
    }
    for name, (x, z, envelope) in point_images.items():
        i, k = np.unravel_index(envelope.argmax(), envelope.shape)
        print(f"{name}: the point at (0, 50) mm images at ({x[i]:.2f}, {z[k]:.2f}) mm")

    layouts = {name: design.caps for name, design in DESIGNS.items()}
    save(
        step2_figure(positions, layouts, windows, speeds, point_images),
        "step2_transmit_design",
    )
