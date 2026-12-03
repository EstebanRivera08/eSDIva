"""
Step 1: a spiral of diverging caps, and why a spiral.

The multilens probe of Haidour et al. (Nat. Commun. 2025) tiles 252 diverging caps on an
18 x 14 grid with a 5.48 mm pitch, 3.6 wavelengths at 1 MHz. A pitch that large repeats
the receive phase pattern in other directions, so every target gets ghost copies: the
grating lobes. Here the same 252 caps are placed on a golden-angle spiral over the same
area. No spacing repeats, so the ghosts never add up in phase and their energy spreads
into a low, diffuse floor instead.

Each cap radiates a diverging wave from its centre of curvature, a virtual source a few
millimetres BEHIND the surface, so the beamformer listens from that point too.

Run it to image one point target with the grid and with the spiral:

    uv run examples/advanced/vector_flow_spiral/step1_spiral_probe.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import hadamard
from scipy.signal import hilbert

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import SAVE_FIG, fig_folder  # noqa: E402
from multilens_element_fit import TARGET_HALF_DEG, optimized_aspheric  # noqa: E402

from esdiva.beamforming import das_volume  # noqa: E402
from esdiva.reception import Reception  # noqa: E402
from esdiva.transducers import CustomTransducer  # noqa: E402
from settings import CAP_SUBDIVISION  # noqa: E402

FIG_FOLDER = fig_folder(__file__)  # expected/ or out/ next to this script.

# One look for every figure of the study: colour-blind-safe hues in a fixed order,
# quiet axes, so the data carries the eye.
COLORS = {
    "blue": "#2a78d6",
    "orange": "#eb6834",
    "aqua": "#1baf7a",
    "yellow": "#eda100",
    "magenta": "#e87ba4",
    "violet": "#6250d6",
    "red": "#e34948",
    "ink": "#0b0b0b",
    "muted": "#52514e",
    "faint": "#a3a29c",
    "grid": "#e8e7e3",
    "surface": "#fcfcfb",
}
SPEED_CMAP = plt.get_cmap("jet")  # speed: blue (slow) to red (fast), the scanner convention
plt.rcParams.update(
    {
        "figure.facecolor": COLORS["surface"],
        "axes.facecolor": COLORS["surface"],
        "savefig.facecolor": COLORS["surface"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.labelcolor": COLORS["muted"],
        "axes.edgecolor": COLORS["faint"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": COLORS["muted"],
        "ytick.color": COLORS["muted"],
        "text.color": COLORS["ink"],
        "legend.frameon": False,
        "lines.linewidth": 2,
        "axes.prop_cycle": plt.cycler(
            color=[COLORS[k] for k in ("blue", "orange", "aqua", "yellow", "magenta")]
        ),
    }
)

C = 1540.0
FC = 1e6
FS = 20e6
N_ELEMENTS = 252
N_TRANSMITS = 4

GRID_SHAPE, GRID_PITCH_MM = (18, 14), 5.48
APERTURE_RADIUS_MM = np.sqrt(GRID_SHAPE[0] * GRID_SHAPE[1] / np.pi) * GRID_PITCH_MM

cap = optimized_aspheric(no_sub_diameter=CAP_SUBDIVISION)
VIRTUAL_SOURCE_DEPTH_MM = float(cap.virtual_source_m[2]) * 1e3
CAP_BEAM_HALF_ANGLE_DEG = TARGET_HALF_DEG  # -6 dB, measured by Haidour et al.


def titled(ax, title, caption):
    """Bold panel title with a muted caption under it saying how to read the panel."""
    lines = caption.count(chr(10)) + 1
    ax.set_title(title, pad=8 + 13 * lines)
    ax.text(
        0,
        1.012,
        caption,
        transform=ax.transAxes,
        va="bottom",
        fontsize=9,
        color=COLORS["muted"],
    )


def spiral_positions():
    """Golden-angle (Vogel) spiral: the same area per cap, no repeated spacing."""
    k = np.arange(N_ELEMENTS)
    radius = APERTURE_RADIUS_MM * np.sqrt((k + 0.5) / N_ELEMENTS)
    angle = k * np.pi * (3 - np.sqrt(5))
    return np.column_stack([radius * np.cos(angle), radius * np.sin(angle), 0 * k])


def grid_positions():
    """The paper's 18 x 14 grid at 5.48 mm pitch."""
    x = (np.arange(GRID_SHAPE[0]) - (GRID_SHAPE[0] - 1) / 2) * GRID_PITCH_MM
    y = (np.arange(GRID_SHAPE[1]) - (GRID_SHAPE[1] - 1) / 2) * GRID_PITCH_MM
    gx, gy = np.meshgrid(x, y)
    return np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])


def make_probe(positions):
    return CustomTransducer([cap] * len(positions), positions, frequency_Hz=FC)


def pulse():
    """Two-cycle Hanning burst at FC: the drive and each piezo's impulse response."""
    t = np.arange(0, 2 / FC, 1 / FS)
    return (np.sin(2 * np.pi * FC * t) * np.hanning(len(t))).astype(np.float32)


def make_simulator(positions):
    """Separate transmit and receive probes, so a one-hot transmit never mutes a receiver."""
    tx, rx = make_probe(positions), make_probe(positions)
    tx.impulse_response = rx.impulse_response = pulse()
    return Reception(tx, rx, fs=FS, c=C, excitation=pulse(), verbose=False)


def central_caps(positions, count=N_TRANSMITS):
    return np.argsort(np.hypot(positions[:, 0], positions[:, 1]))[:count]


def diverging_transmits(positions, firing_caps=None):
    """One diverging wave per firing cap (default: the central ones); every cap listens."""
    if firing_caps is None:
        firing_caps = central_caps(positions)
    events = []
    for element in firing_caps:
        apodization = np.zeros(len(positions), np.float32)
        apodization[element] = 1.0
        events.append(
            {
                "delays": np.zeros(len(positions), np.float32),
                "apodization": apodization,
                "virtual_source_mm": positions[element]
                + [0, 0, VIRTUAL_SOURCE_DEPTH_MM],
            }
        )
    return events


def hadamard_coded(events):
    """The same caps fired together, one row of an n x n Hadamard matrix per emission.

    Every cap fires at every emission with polarity +1 or -1 (signed apodization), so
    each emission carries n caps of energy; the n rows take turns, so one frame is
    still n emissions. An event may fire a group of caps with delays (a synthesized
    source); each cap belongs to one event, so the delays simply add. n (the number of
    events) must be a power of 2.
    """
    return [
        {
            "delays": sum(e["delays"] for e in events),  # caps never share events
            "apodization": sum(s * e["apodization"] for s, e in zip(code, events)),
        }
        for code in hadamard(len(events))
    ]


def decode(coded_rf, n):
    """Back to one cap per image: H^-1 = H^T / n for a Hadamard matrix, frame by frame.

    Exact only if the blood stands still during the n coded emissions of a frame.
    Receiver noise adds incoherently over the n rows while the echo adds coherently,
    so each decoded image has sqrt(n) more SNR than one cap fired alone.
    """
    codes = hadamard(n)
    frames = coded_rf.reshape(-1, n, *coded_rf.shape[1:])
    decoded = np.einsum("ij,fi...->fj...", codes, frames) / n
    return decoded.reshape(coded_rf.shape).astype(np.float32)


def listening_probe(positions):
    """The probe as the beamformer sees it: every cap moved back to its virtual source."""
    to_virtual_sources = np.eye(4)
    to_virtual_sources[2, 3] = VIRTUAL_SOURCE_DEPTH_MM
    probe = make_probe(positions)
    probe.transform(to_virtual_sources)
    return probe


def beamform(rf, coords, events, probe, grid_mm, listening=None, fnum=0.2):
    """Delay-and-sum, compounding the events coherently.

    Hearing from behind the surface lengthens both legs by |z_vs|, a constant
    round trip that `t_offset_s` removes. `listening` keeps only the chosen receivers;
    `fnum` keeps, for each voxel, the caps within z/(2 fnum) of it laterally (0.2: all).
    """
    if listening is not None:
        rf = rf * listening[None, :, None]
    return das_volume(
        rf,
        coords,
        events,
        probe,
        grid_mm,
        c=C,
        fnum=fnum,
        rx_apodization="rect",
        t_offset_s=2 * VIRTUAL_SOURCE_DEPTH_MM * 1e-3 / C,
    )


def envelope_db(volume):
    envelope = np.abs(hilbert(volume, axis=-1))
    return 20 * np.log10(envelope / envelope.max() + 1e-6)


if __name__ == "__main__":
    spiral = spiral_positions()
    spacing = np.linalg.norm(spiral[:, None] - spiral[None], axis=-1)
    np.fill_diagonal(spacing, np.inf)
    print(f"{N_ELEMENTS} caps on a spiral of radius {APERTURE_RADIUS_MM:.1f} mm")
    print(
        f"Closest caps {spacing.min():.2f} mm apart, cap diameter {cap.diameter * 1e3:.2f} mm"
    )
    print(f"Virtual source {-VIRTUAL_SOURCE_DEPTH_MM:.2f} mm behind each cap")

    point = np.array([[0.0, 0.0, 50.0]], np.float32)
    focal_plane = {
        "x_extent": [-40, 40],
        "y_extent": [-40, 40],
        "z_extent": [47, 53],
        "dx": 0.5,
        "dy": 0.5,
        "dz": 0.2,
    }
    fig, axs = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    for ax, (name, positions) in zip(
        axs, [("Grid 18 x 14", grid_positions()), ("Golden spiral", spiral)]
    ):
        events = diverging_transmits(positions)
        rf, coords = make_simulator(positions).sequence_rf(point, [1.0], events)
        volume, axes = beamform(
            rf, coords, events, listening_probe(positions), focal_plane
        )
        image = ax.pcolormesh(
            axes["x_mm"],
            axes["y_mm"],
            envelope_db(volume).max(axis=2).T,
            cmap="gray",
            vmin=-40,
            vmax=0,
        )
        ax.set(title=f"{name}: point at 50 mm", xlabel="x (mm)", ylabel="y (mm)")
        ax.set_aspect("equal")
    fig.colorbar(image, ax=axs, label="dB")

    if SAVE_FIG:
        fig.savefig(FIG_FOLDER / "spiral_vs_grid.png", dpi=130)
    else:
        plt.show()
