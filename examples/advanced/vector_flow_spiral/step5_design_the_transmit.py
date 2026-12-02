"""
Step 5: design the insonification on paper, before simulating anything.

Three questions decide the transmit sequence of a vector-flow study:

1. HOW MANY transmits per frame? Every emission waits for the deepest echo, so the
   emission rate is capped (PRF_max = c / 2 z_max). N transmits per frame divide it:
   PRF_doppler = PRF_emission / N. That sets the aliasing limit, how long an ensemble
   lasts, and how far the blood moves while one frame is being built.
2. WHERE do the transmits come from? A Doppler projection points along (a_tx + a_rx)/2.
   Receive petals tilt only the a_rx half; sources spread over the aperture tilt the
   a_tx half too. But a diverging cap only covers about +-33 deg, so a source placed far
   out barely reaches the vessel.
3. HOW are they fired? Compounded (summed into one image: sqrt(n) more SNR, one
   direction), one by one (n directions, each at single-cap SNR), or Hadamard-coded (all
   caps fire every emission with +-1 signs and the n images are decoded: n directions
   AND sqrt(n) more SNR, as long as the blood barely moves during the n emissions).

The estimator inverts the projections with the pseudo-inverse P = pinv(A), A stacking
the projection directions. Independent projection noise sigma_k then becomes velocity
noise sqrt(sum_k P_ik^2 sigma_k^2). Two kinds of noise matter:

- speckle: the same in every projection, whatever its signal level. Only the geometry
  of A matters (all sigma_k = 1).
- receiver noise: sigma_k = 1 / (signal of projection k), the signal being the caps'
  beam level toward the point, times sqrt(n) when n caps are compounded or decoded.

The ring-radius sweep shows the two pulling apart: wide rings help against speckle and
hurt against receiver noise. The best radius depends on which one dominates; step 6
measures both on the central design and asks `best_ring_radius` for the compromise.

What this paper model assumes, so read it as a trend, not an answer:

- one point, the vessel centre on the probe axis: the easiest point, so nothing about
  how the error changes along the tube;
- a disc-like transmit beam, and no receive directivity: every cap of a group counts
  and a_rx points from the group centroid;
- speckle independent and equal in every projection, whereas projections that share a
  transmit or overlap in receive see correlated speckle (it overrates diversity);
- no resolution, clutter filter, or blood motion.

Step 7 runs the same question through the full simulation.

    uv run examples/advanced/vector_flow_spiral/step5_design_the_transmit.py
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import j1

from step1_spiral_probe import (
    APERTURE_RADIUS_MM,
    CAP_BEAM_HALF_ANGLE_DEG,
    SAVE_FIG,
    C,
    central_caps,
    diverging_transmits,
    spiral_positions,
)
from step2_flow_phantom import ENSEMBLE, PEAK_VELOCITY, PRF_EMISSION, VESSEL_CENTER_MM
from step4_vector_flow import receive_groups, sensitivity

ECHO_FREQUENCY_HZ = 0.68e6  # measured on the beamformed echo in step 4
BEAM_RADIUS_MM = VESSEL_CENTER_MM[2] * np.tan(np.deg2rad(CAP_BEAM_HALF_ANGLE_DEG))
BORDER_RADIUS_MM = (
    APERTURE_RADIUS_MM / 2
)  # where the centre receive group meets the petals
RING_RADII_MM = np.arange(4.0, 46.0, 1.0)

positions = spiral_positions()


def caps_on_ring(count, radius_mm, rotation_deg=0.0):
    """The caps nearest to `count` points spread evenly on a ring (0 deg = +x petal).

    A cap already taken is skipped: firing one cap twice only repeats a projection.
    """
    azimuth = np.deg2rad(rotation_deg) + 2 * np.pi * np.arange(count) / count
    chosen = []
    for angle in azimuth:
        target = radius_mm * np.array([np.cos(angle), np.sin(angle)])
        distance = np.linalg.norm(positions[:, :2] - target, axis=-1)
        distance[chosen] = np.inf
        chosen.append(distance.argmin())
    return np.array(chosen)


def transmit_groups(n_transmits, mode):
    """Which emissions are summed into one image: all of them, or each on its own."""
    if mode == "compounded":
        return [range(n_transmits)]
    return [[i] for i in range(n_transmits)]


def beam_level(point_mm, event):
    """Amplitude a cap sends toward a point: a disc-like bell, -6 dB at the cap half-angle."""
    offset = point_mm - event["virtual_source_mm"]
    sin_angle = np.hypot(offset[0], offset[1]) / np.linalg.norm(offset)
    x = 2.21536 * sin_angle / np.sin(np.deg2rad(CAP_BEAM_HALF_ANGLE_DEG)) + 1e-9
    return abs(2 * j1(x) / x)


def noise_gain(firing_caps, mode, noise="receiver", point_mm=VESSEL_CENTER_MM):
    """Velocity noise (vx, vy, vz) per unit of projection noise, for one design."""
    events = diverging_transmits(positions, firing_caps)
    directions, sigmas = [], []
    for group in transmit_groups(len(events), mode):
        group_events = [events[i] for i in group]
        signal = np.mean([beam_level(point_mm, e) for e in group_events])
        coherent_gain = np.sqrt(len(events) if mode == "hadamard" else len(group))
        for listening in receive_groups(positions).values():
            directions.append(sensitivity(point_mm, group_events, listening))
            sigmas.append(1 / (signal * coherent_gain) if noise == "receiver" else 1)
    unmix = np.linalg.pinv(np.array(directions))
    return np.sqrt(unmix**2 @ np.array(sigmas) ** 2)


def lateral(gain):
    return gain[:2].mean()


def ring_curves(count=4, rotation_deg=0.0):
    """Lateral velocity noise against ring radius, for speckle and for receiver noise."""
    return {
        noise: np.array(
            [
                lateral(
                    noise_gain(
                        caps_on_ring(count, r, rotation_deg), "one by one", noise
                    )
                )
                for r in RING_RADII_MM
            ]
        )
        for noise in ("speckle", "receiver")
    }


def ring_total_sd(speckle_sd, receiver_sd, count=4):
    """Total lateral SD (% of peak) against ring radius, given both noise terms measured
    on the central one-by-one design: each term scales with its own gain, and they add
    in power. The two curves pull in opposite directions, so the best radius is where
    their sum is lowest, and it moves outward as the receiver noise drops."""
    central = central_caps(positions)
    speckle_scale = speckle_sd / lateral(noise_gain(central, "one by one", "speckle"))
    receiver_scale = receiver_sd / lateral(
        noise_gain(central, "one by one", "receiver")
    )
    curves = ring_curves(count)
    return np.hypot(
        speckle_scale * curves["speckle"], receiver_scale * curves["receiver"]
    )


def best_ring_radius(speckle_sd, receiver_sd, count=4):
    total = ring_total_sd(speckle_sd, receiver_sd, count)
    return RING_RADII_MM[total.argmin()], total.min()


def ring_sweep_figure(measured=None):
    """The two noise curves against ring radius; with `measured` = (speckle_sd,
    receiver_sd, regime name), a third panel adds them and marks the best radius."""
    n_panels = 2 if measured is None else 3
    fig, axs = plt.subplots(
        1, n_panels, figsize=(6 * n_panels, 4.8), layout="constrained"
    )
    for ax, noise, title in [
        (axs[0], "speckle", "Speckle only: wider is better"),
        (axs[1], "receiver", "Receiver noise only: closer is better"),
    ]:
        for rotation, color, where in [
            (0, "#257de0", "facing the receive petals"),
            (45, "#f47230", "between the receive petals"),
        ]:
            curve = ring_curves(4, rotation)[noise]
            ax.plot(RING_RADII_MM, curve, color=color, lw=2, label=f"4 caps {where}")
        ax.set(title=title, ylabel="lateral velocity noise (relative)")
    axs[0].legend(frameon=False, loc="lower left")
    if measured is not None:
        speckle_sd, receiver_sd, regime = measured
        total = ring_total_sd(speckle_sd, receiver_sd)
        best = RING_RADII_MM[total.argmin()]
        axs[2].plot(RING_RADII_MM, total, color="#191919", lw=2)
        axs[2].plot(best, total.min(), "o", ms=9, color="#e0245e")
        axs[2].set(
            title=f"Both, at {regime}",
            ylabel="predicted lateral SD (% of peak velocity)",
        )
    for ax in axs:
        for radius, text, style in [
            (BORDER_RADIUS_MM, "centre / petal\nreceive border", ":"),
            (BEAM_RADIUS_MM, "cap beam reaches\nthe vessel at -6 dB", "--"),
        ]:
            ax.axvline(radius, color="#666666", ls=style, lw=1)
            ax.annotate(
                text,
                (radius, 0.97),
                xycoords=("data", "axes fraction"),
                xytext=(4, 0),
                textcoords="offset points",
                va="top",
                fontsize=8.5,
                color="#666666",
            )
        if measured is not None:
            ax.axvline(best, color="#e0245e", lw=1.5)
            ax.annotate(
                f"best radius\n{best:.0f} mm",
                (best, 0.55),
                xycoords=("data", "axes fraction"),
                xytext=(4, 0),
                textcoords="offset points",
                fontsize=8.5,
                color="#e0245e",
            )
        ax.set_xlabel("ring radius on the probe (mm)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#e6e6e6")
    fig.suptitle(
        "Where should 4 separately fired caps sit? Lower is better "
        "(vessel centre, 50 mm deep)",
        fontsize=13,
    )
    return fig


if __name__ == "__main__":
    print("1. The time budget (same emission rate, same 8-frame ensemble)")
    print(
        "   transmits | Doppler PRF | aliasing limit | ensemble | peak phase per frame"
    )
    for n_transmits in (1, 2, 4, 8, 16):
        prf_doppler = PRF_EMISSION / n_transmits
        nyquist = C * prf_doppler / (4 * ECHO_FREQUENCY_HZ)
        phase_deg = 720 * ECHO_FREQUENCY_HZ * PEAK_VELOCITY / (C * prf_doppler)
        print(
            f"   {n_transmits:9d} | {prf_doppler / 1e3:8.2f} kHz | {nyquist:9.2f} m/s"
            f" | {ENSEMBLE / prf_doppler * 1e3:5.1f} ms | {phase_deg:6.0f} deg"
        )

    print(
        "\n2-3. Lateral velocity noise at the vessel centre, per unit projection noise"
    )
    print(f"   {'design':32s} speckle  receiver")
    for name, caps, mode in [
        ("4 central, compounded", central_caps(positions), "compounded"),
        ("4 central, one by one", central_caps(positions), "one by one"),
        ("4 central, Hadamard", central_caps(positions), "hadamard"),
        ("4 beam ring, one by one", caps_on_ring(4, BEAM_RADIUS_MM), "one by one"),
    ]:
        print(
            f"   {name:32s} {lateral(noise_gain(caps, mode, 'speckle')):6.2f}"
            f"  {lateral(noise_gain(caps, mode, 'receiver')):7.2f}"
        )

    if not SAVE_FIG:  # step 6 saves the full version, with the measured noise terms
        ring_sweep_figure()
        plt.show()
