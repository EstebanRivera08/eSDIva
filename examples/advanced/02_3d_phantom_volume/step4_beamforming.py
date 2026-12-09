"""
Step 4 — beamform each transmit event to IQ, compound coherently, measure.

The standard volumetric pipeline:

1. Delay-and-sum per event with `das_volume`. The transmit wavefront (here a diverging
   wave) is recovered from the event's own delays and virtual source; every voxel reads
   its aligned sample from every channel. Receive aperture: full width, rect. The ~1
   lambda elements already taper the aperture through their directivity (an edge element
   sees a mid-depth voxel at ~30 deg and weighs x0.6), so a Hann window on top tapers
   twice and doubles the PSF (measured: 0.98 mm vs 0.52 mm on the ZeUS).
2. IQ per event: the analytic signal along depth (Hilbert transform); its magnitude is
   the envelope.
3. Coherent compounding: the per-event IQ volumes are added as complex numbers. True
   echoes add in phase; the tilt-dependent transmit fringes average down as 1 / N.
4. Time-gain compensation (`depth_gain` of step 1), then a 30 dB log display.

Outputs: the compounded IQ volume and its axes in ``out/<scenario>/IQ/`` (step 5 reads
it, nothing is beamformed twice), contrast / speckle / wire-width metrics (printed and
in ``out/<scenario>/metrics.json``), and two figures.

Run with (pick the scenario in step 1 or via the SCENARIO env var):
    uv run examples/advanced/02_3d_phantom_volume/step4_beamforming.py
"""

# %% Setup.
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import hilbert

sys.path.insert(0, str(Path(__file__).parents[1]))  # advanced/, for config.py.
sys.path.insert(0, str(Path(__file__).parent))
from config import SAVE_FIG
from step1_define_phantom_TX_RX import (
    C,
    FIG_DIR,
    IQ_DIR,
    OUT_DIR,
    RF_DIR,
    SC,
    SCENARIO,
    depth_gain,
    dw_events,
    lateral_psf_mm,
    phantom_map,
)

from esdiva.beamforming import das_volume
from esdiva.io import RFDataset
from esdiva.utilities import to_dB

FNUM = 0.5  # full receive aperture (see point 1 above)
RX_APOD = "rect"
DB_RANGE = 30  # after the depth gain, speckle fills 30 dB of grey
GRID = SC["grid"]
# Every exclusion margin scales with the PSF, so the same masks work from the 0.3 mm
# ZeUS PSF to the 0.8 mm Vermon PSF.
MARGIN = max(0.5, 1.5 * lateral_psf_mm(SC))


# %% Beamform: one event at a time, to IQ, summed coherently.
def beamform_compound(rf, coords, events, probe):
    """Coherent compound of the events: sum over events of the IQ volume (Nx, Ny, Nz).
    `t0_per_event` is already the beamforming reference, so no `t_offset_s` is needed."""
    iq = 0
    for e, event in enumerate(events):
        one_event = {
            "dt": coords["dt"],
            "t0_per_event": coords["t0_per_event"][e : e + 1],
        }
        volume, axes = das_volume(
            rf[e : e + 1],
            one_event,
            [event],
            probe,
            GRID,
            c=C,
            fnum=FNUM,
            rx_apodization=RX_APOD,
        )
        iq = iq + hilbert(volume, axis=2)  # analytic signal along depth
    return iq, axes


# %% Measure: contrast of each target against clean speckle, and wire widths.
def target_masks(X, Y, Z):
    """Core of each target (70 % of its radius: no partial-volume rim) and the clean
    speckle around them (every voxel at least MARGIN away from every target)."""
    cores, speckle = [], np.ones(X.shape, bool)
    for (cx, cz), r, _ in SC["tubes"]:
        d2 = (X - cx) ** 2 + (Z - cz) ** 2
        cores.append(d2 < (0.7 * r) ** 2)
        speckle &= d2 > (r + MARGIN) ** 2
    for (cx, cy, cz), r, _ in SC["spheres"]:
        d2 = (X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz) ** 2
        cores.append(d2 < (0.7 * r) ** 2)
        speckle &= d2 > (r + MARGIN) ** 2
    speckle &= np.abs(X - SC["wire_x"]) > MARGIN
    # Off the grid rim, where the receive aperture is clipped. After the depth gain the
    # mean envelope is flat in depth, so speckle from any depth is a fair background.
    speckle &= (Z > Z.min() + 0.5) & (Z < Z.max() - 0.5)
    return cores, speckle


def fwhm_mm(profile, axis_mm):
    """Full width at half maximum of a 1-D envelope profile (mm), walked outward from
    the peak so a bright neighbour inside the window cannot widen it."""
    ip = int(np.argmax(profile))
    half = profile[ip] / 2.0
    lo = ip
    while lo > 0 and profile[lo - 1] >= half:
        lo -= 1
    hi = ip
    while hi < profile.size - 1 and profile[hi + 1] >= half:
        hi += 1
    return axis_mm[hi] - axis_mm[lo]


def measure(env, x_mm, y_mm, z_mm):
    """Contrast (dB) of each target against speckle, speckle mean / SD, wire FWHMs."""
    X, Y, Z = np.meshgrid(x_mm, y_mm, z_mm, indexing="ij")
    (cyst, tube, tube_below, sphere), speckle = target_masks(X, Y, Z)
    background = env[speckle].mean()
    metrics = {
        name: 20 * np.log10(env[core].mean() / background)
        for name, core in [
            ("cyst_dB", cyst),
            ("lesion_dB", tube),
            ("lesion2_dB", tube_below),
            ("sphere_dB", sphere),
        ]
    }
    metrics["speckle_SNR"] = background / env[speckle].std()

    # Window wide enough for the widest PSF, narrow enough (<= 1.5 mm) that the x4 tube
    # 1.7 mm away never out-shines the wire inside it.
    iy0 = np.argmin(np.abs(y_mm))
    ix_wire = np.argmin(np.abs(x_mm - SC["wire_x"]))
    window = np.abs(x_mm - SC["wire_x"]) < min(max(0.8, 2.5 * lateral_psf_mm(SC)), 1.5)
    for zw in SC["wire_z"]:
        iz = np.argmin(np.abs(z_mm - zw))
        near = np.abs(z_mm - zw) < 0.8
        lateral = fwhm_mm(env[window, iy0, iz], x_mm[window])
        axial = fwhm_mm(env[ix_wire, iy0, near], z_mm[near])
        metrics[f"wire_z{zw:g}_lat_FWHM_mm"] = lateral
        metrics[f"wire_z{zw:g}_ax_FWHM_mm"] = axial
    return metrics


def print_metrics(metrics):
    # Truth: the cyst is empty, the x4 targets are +12 dB, and fully developed speckle
    # has mean / SD = 1.91.
    print("Contrast against the speckle around the targets:")
    print(f"  empty cyst         {metrics['cyst_dB']:+6.1f} dB")
    print(f"  x4 tube            {metrics['lesion_dB']:+6.1f} dB")
    print(f"  x4 tube below cyst {metrics['lesion2_dB']:+6.1f} dB")
    print(f"  x4 sphere          {metrics['sphere_dB']:+6.1f} dB")
    print(f"Speckle mean / SD: {metrics['speckle_SNR']:.2f}")
    widths = ", ".join(
        f"{metrics[f'wire_z{zw:g}_lat_FWHM_mm']:.2f} mm at z = {zw:g}"
        for zw in SC["wire_z"]
    )
    print(f"Wire width across the beam: {widths}")


# %% Figures: three planes (through the tubes, through the sphere, a C-plane).
def three_planes(x_mm, y_mm, z_mm):
    """Each plane: (title, cut of a volume, extent, x/y labels, imshow origin)."""
    iy0 = np.argmin(np.abs(y_mm))
    iy_sphere = np.argmin(np.abs(y_mm - SC["spheres"][0][0][1]))
    iz_tier = np.argmin(np.abs(z_mm - SC["tier_z"]))
    side = [x_mm[0], x_mm[-1], z_mm[-1], z_mm[0]]
    top = [x_mm[0], x_mm[-1], y_mm[0], y_mm[-1]]
    y_sphere = SC["spheres"][0][0][1]
    return [
        ("y = 0", lambda v: v[:, iy0, :].T, side, ("x (mm)", "z (mm)"), "upper"),
        (
            f"y = {y_sphere:+.0f} mm",
            lambda v: v[:, iy_sphere, :].T,
            side,
            ("x (mm)", "z (mm)"),
            "upper",
        ),
        (
            f"z = {SC['tier_z']:g} mm",
            lambda v: v[:, :, iz_tier].T,
            top,
            ("x (mm)", "y (mm)"),
            "lower",
        ),
    ]


def save_or_show(name):
    plt.savefig(str(FIG_DIR / f"{SCENARIO}_{name}.png"), dpi=150, bbox_inches="tight")
    if not SAVE_FIG:
        plt.show()
    plt.close()


def bmode_figure(env_db, planes):
    y_sphere = SC["spheres"][0][0][1]
    titles = [
        "y = 0 (cyst + lesion tubes)",
        f"y = {y_sphere:+.0f} (sphere above cyst)",
        None,
    ]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, (title, cut, extent, (xl, yl), origin), name in zip(axs, planes, titles):
        image = ax.imshow(
            cut(env_db),
            origin=origin,
            cmap="gray",
            vmin=-DB_RANGE,
            vmax=0,
            aspect="equal",
            extent=extent,
        )
        ax.set(title=name or f"C-plane {title}", xlabel=xl, ylabel=yl)
    fig.colorbar(image, ax=axs, label="dB", shrink=0.8)


def mark_wires(ax, title):
    """The wires run along y at x = wire_x: points in an x-z plane, a line in the C-plane."""
    if title.startswith("z"):
        ax.axvline(SC["wire_x"], color="r", lw=0.6, ls=":")
        ax.plot(SC["wire_x"], 0, "r+", ms=12, mew=2)
    else:
        for zw in SC["wire_z"]:
            ax.plot(SC["wire_x"], zw, "r+", ms=12, mew=2)


def truth_vs_image_figure(truth, env_db, planes):
    fig, axs = plt.subplots(2, 3, figsize=(14, 8))
    for j, (title, cut, extent, (xl, yl), origin) in enumerate(planes):
        axs[0, j].imshow(
            cut(truth),
            origin=origin,
            cmap="gray",
            vmin=0,
            vmax=2,
            extent=extent,
            aspect="equal",
        )
        axs[0, j].set(title=f"phantom · {title}", xlabel=xl, ylabel=yl)
        image = axs[1, j].imshow(
            cut(env_db),
            origin=origin,
            cmap="gray",
            vmin=-DB_RANGE,
            vmax=0,
            extent=extent,
            aspect="equal",
        )
        axs[1, j].set(title=f"image · {title}", xlabel=xl, ylabel=yl)
        mark_wires(axs[0, j], title)
    # One dB bar for the image row; the phantom row is a 0-2 echogenicity map.
    fig.colorbar(
        image, ax=axs.ravel().tolist(), location="right", shrink=0.6, label="dB"
    )


# %% Run.
if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rf, coords = RFDataset(RF_DIR).load_all()
    contents = json.loads((RF_DIR / "contents.json").read_text())
    sim_total = sum(ev.get("duration_s") or 0.0 for ev in contents["events"].values())

    probe = SC["make_probe"](SC["fc"])
    events = dw_events(probe, SC["vs_mm"])  # delays + virtual_source_mm per event
    t_bf = time.perf_counter()
    iq, axes = beamform_compound(rf, coords, events, probe)
    t_bf = time.perf_counter() - t_bf
    x_mm, y_mm, z_mm = axes["x_mm"], axes["y_mm"], axes["z_mm"]
    print(f"{len(events)} events beamformed and compounded in {t_bf:.0f} s")

    IQ_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        IQ_DIR / "iq_volume.npz",
        iq=iq.astype(np.complex64),
        x_mm=x_mm,
        y_mm=y_mm,
        z_mm=z_mm,
    )

    env = np.abs(iq) * depth_gain(iq, x_mm, SC)[None, None, :]
    metrics = measure(env, x_mm, y_mm, z_mm)
    print_metrics(metrics)
    (OUT_DIR / "metrics.json").write_text(
        json.dumps(
            {
                "sim_total_s": sim_total,
                "beamform_s": t_bf,
                "n_voxels": int(np.prod(iq.shape)),
                "metrics": {k: float(v) for k, v in metrics.items()},
            },
            indent=2,
        )
    )

    env_db = to_dB(env)
    planes = three_planes(x_mm, y_mm, z_mm)
    bmode_figure(env_db, planes)
    save_or_show("bmode")
    box = {k: GRID[k] for k in ("x_extent", "y_extent", "z_extent")}
    truth = phantom_map(box, env.shape, SC["tubes"], SC["spheres"])
    truth_vs_image_figure(truth, env_db, planes)
    save_or_show("slices_compare")
