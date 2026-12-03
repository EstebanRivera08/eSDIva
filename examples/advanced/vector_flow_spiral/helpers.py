"""
Figures and scores shared by the six steps.

Nothing here simulates or beamforms: the step scripts do the acoustics and hand their
results over. First the look of every figure, then how an estimate is scored against
the known flow, then one figure function per step.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.patches import Wedge
from scipy.linalg import hadamard
from scipy.ndimage import map_coordinates

sys.path.append(str(Path(__file__).parents[1]))
from config import SAVE_FIG, fig_folder  # noqa: E402

from settings import N_BLOOD  # noqa: E402
from step1_probe_and_phantom import (  # noqa: E402
    APERTURE_RADIUS_MM,
    FLOW_DIRECTION,
    PEAK_VELOCITY,
    PRF_EMISSION,
    TISSUE_BOX_MM,
    VESSEL_CENTER_MM,
    VESSEL_LENGTH_MM,
    VESSEL_RADIUS_MM,
    C as C_SOUND,
    along_and_across,
    true_velocity,
)

FIG_FOLDER = fig_folder(__file__)  # expected/ or out/ next to this script
COLORS = {
    "blue": "#2a78d6",
    "orange": "#eb6834",
    "aqua": "#1baf7a",
    "yellow": "#eda100",
    "violet": "#6250d6",
    "red": "#e34948",
    "ink": "#0b0b0b",
    "muted": "#52514e",
    "faint": "#a3a29c",
    "grid": "#e8e7e3",
    "surface": "#fcfcfb",
}
SPEED_CMAP = plt.get_cmap("jet")  # blue (slow) to red (fast), the scanner convention
plt.rcParams.update(
    {
        "figure.facecolor": COLORS["surface"],
        "axes.facecolor": COLORS["surface"],
        "savefig.facecolor": COLORS["surface"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": COLORS["muted"],
        "axes.edgecolor": COLORS["faint"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": COLORS["grid"],
        "axes.axisbelow": True,
        "xtick.color": COLORS["muted"],
        "ytick.color": COLORS["muted"],
        "text.color": COLORS["ink"],
        "legend.frameon": False,
        "lines.linewidth": 2,
    }
)
POOL_MM = 1.0  # arrows of the 2-D cuts: one per 1 x 1 mm block
SCORE_POOL_MM = 2.0  # blocks scored for precision and recall, and the 3-D arrows
CAPTION = {"va": "bottom", "fontsize": 9, "color": COLORS["muted"]}
SUPTITLE = {"x": 0.01, "ha": "left", "fontsize": 14, "fontweight": "bold"}
DB_GRAY = {"cmap": "gray", "vmin": -40, "vmax": 0}  # B-mode images, 40 dB


def titled(ax, title, caption):
    """Bold title with a plain caption under it saying how to read the panel."""
    ax.set_title(title, pad=8 + 13 * (caption.count("\n") + 1))
    ax.text(0, 1.012, caption, transform=ax.transAxes, **CAPTION)


def save(fig, name):
    if SAVE_FIG:
        fig.savefig(FIG_FOLDER / f"{name}.png", dpi=130)
        plt.close(fig)
    else:
        plt.show()


# --- Scoring: the phantom is known, so every estimate is checked against the truth. ---


def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def voxel_step(voxels):
    return [
        voxels[1, 0, 0, 0] - voxels[0, 0, 0, 0],
        voxels[0, 1, 0, 1] - voxels[0, 0, 0, 1],
        voxels[0, 0, 1, 2] - voxels[0, 0, 0, 2],
    ]


def trust(flow_power, residual):
    """How far to believe a voxel: a strong blood echo whose projections agree.

    Flow power is the echo left after the clutter filter; the residual (m/s) is how
    much the projections disagree with the fitted vector. The 5 %-of-peak floor keeps
    projections that agree by chance from dominating.
    """
    return flow_power / (residual**2 + (0.05 * PEAK_VELOCITY) ** 2)


def pool(values, weight, block):
    """Weighted mean of `values` (..., k) over blocks of `block` samples per axis, and
    each block's summed weight. Samples past the last whole block are dropped."""
    shape = [n // b * b for n, b in zip(weight.shape, block)]
    crop = tuple(slice(0, n) for n in shape)
    split = [d for n, b in zip(shape, block) for d in (n // b, b)]
    w = np.nan_to_num(weight[crop]).reshape(split)
    v = np.nan_to_num(values[crop]).reshape(*split, values.shape[-1])
    inner = tuple(range(1, 2 * len(block), 2))
    total = w.sum(axis=inner)
    mean = (v * w[..., None]).sum(axis=inner) / np.maximum(total, 1e-30)[..., None]
    return mean, total


def kept_blocks(points, velocity, weight, block, keep=0.05):
    """Block centres, trust-pooled vectors, and which blocks are shown: those whose
    trust reaches `keep` of the best block."""
    pooled, total = pool(velocity, weight, block)
    centres, _ = pool(points, np.ones(weight.shape), block)
    return centres, pooled, total >= keep * total.max()


def score(velocity, flow_power, residual, voxels):
    """Four numbers, in % (errors of the 0.5 m/s peak), over the vessel core (true
    speed above half the peak), each the mean over the three thirds of the tube:

    - random error: spread of the lateral components around their own mean;
    - systematic error: length of the mean error vector (what averaging cannot remove);
    - precision: shown 2 mm arrows that sit on real flow;
    - recall: vessel blocks that show an arrow.

    Also, for the detailed figure: random error and mean signed error per component
    (vx, vy, vz), and random and systematic error per third (shallow, middle, deep).
    """
    core = np.linalg.norm(true_velocity(voxels), axis=-1) > 0.5 * PEAK_VELOCITY
    third = np.digitize(
        along_and_across(voxels)[0], np.array([-1, 1]) * VESSEL_LENGTH_MM / 6
    )
    error = 100 * (velocity - true_velocity(voxels)) / PEAK_VELOCITY
    parts = [error[core & (third == k)] for k in range(3)]
    block = tuple(int(round(SCORE_POOL_MM / s)) for s in voxel_step(voxels))
    centres, _, kept = kept_blocks(voxels, velocity, trust(flow_power, residual), block)
    inside = np.linalg.norm(true_velocity(centres), axis=-1) > 0
    return {
        "random": np.mean([p[:, :2].std(axis=0).mean() for p in parts]),
        "systematic": np.mean([np.linalg.norm(p.mean(axis=0)) for p in parts]),
        "precision": 100 * inside[kept].mean(),
        "recall": 100 * kept[inside].mean(),
        "random xyz": np.mean([p.std(axis=0) for p in parts], axis=0),
        "bias xyz": np.mean([p.mean(axis=0) for p in parts], axis=0),
        "random thirds": [p[:, :2].std(axis=0).mean() for p in parts],
        "systematic thirds": [np.linalg.norm(p.mean(axis=0)) for p in parts],
    }


# --- Cuts through the vessel, and the flow drawn on them. ---


def vessel_frame():
    """Unit vectors along the vessel (u), across it horizontally (side), and across it
    toward depth (w)."""
    side = unit(np.cross(FLOW_DIRECTION, [0.0, 0.0, 1.0]))
    return FLOW_DIRECTION, side, np.cross(side, FLOW_DIRECTION)


def sample(volume, axes, points):
    """Linear interpolation of a voxel volume (Nx, Ny, Nz[, k]) at points (mm)."""
    grid = [np.asarray(a) for a in axes.values()]
    index = [(points[..., k] - g[0]) / (g[1] - g[0]) for k, g in enumerate(grid)]
    if volume.ndim == 3:
        return map_coordinates(volume, index, order=1, cval=np.nan)
    return np.stack(
        [sample(volume[..., k], axes, points) for k in range(volume.shape[-1])], -1
    )


def vessel_cut(step):
    """The plane holding the vessel axis and the depth direction: along (s), across (t)
    and the points (S, T, 3)."""
    u, _, w = vessel_frame()
    s = np.arange(-VESSEL_LENGTH_MM / 2 - 6, VESSEL_LENGTH_MM / 2 + 6, step)
    t = np.arange(-VESSEL_RADIUS_MM - 6, VESSEL_RADIUS_MM + 6, step)
    return s, t, VESSEL_CENTER_MM + s[:, None, None] * u + t[None, :, None] * w


def flow_cut(ax, velocity, flow_power, residual, axes, pool_mm=(POOL_MM, POOL_MM)):
    """Power Doppler along the vessel, with trust-pooled arrows (coloured by speed) over
    the true flow (white); one arrow per block of `pool_mm` (along, across the vessel).
    Returns the arrows, for a colour bar."""
    u, _, w = vessel_frame()
    step = float(np.diff(axes["z_mm"][:2])[0])
    s, t, plane = vessel_cut(step)
    power_db = 10 * np.log10(flow_power / flow_power.max() + 1e-6)
    ax.imshow(
        np.nan_to_num(sample(power_db, axes, plane), nan=-60).T,
        extent=[s[0], s[-1], t[-1], t[0]],
        cmap="gray",
        vmin=-30,
        vmax=0,
    )
    block = tuple(int(round(size / step)) for size in pool_mm)
    centres, arrows, kept = kept_blocks(
        plane,
        sample(velocity, axes, plane),
        np.nan_to_num(sample(trust(flow_power, residual), axes, plane)),
        block,
    )
    centres, arrows = centres[kept], arrows[kept]
    truth = true_velocity(centres)
    at = np.stack([(centres - VESSEL_CENTER_MM) @ u, (centres - VESSEL_CENTER_MM) @ w])
    style = {
        "angles": "xy",
        "scale_units": "xy",
        "scale": PEAK_VELOCITY / (0.9 * pool_mm[0]),
    }
    ax.quiver(
        *at, truth @ u, truth @ w, color="white", width=0.0009 * pool_mm[0], **style
    )
    measured = ax.quiver(
        *at,
        arrows @ u,
        arrows @ w,
        np.linalg.norm(arrows, axis=-1),
        cmap=SPEED_CMAP,
        clim=(0, PEAK_VELOCITY),
        width=0.0018 * pool_mm[0],
        **style,
    )
    for edge in (-VESSEL_RADIUS_MM, VESSEL_RADIUS_MM):
        ax.axhline(edge, color=COLORS["yellow"], ls=(0, (4, 3)), lw=1)
    ax.set(xlabel="along the vessel (mm)", ylabel="across, in depth (mm)")
    ax.grid(False)
    return measured


def slices_figure(velocity, flow_power, residual, axes, title):
    """Longitudinal cut with arrows (A), the lumen seen end-on (B), the profile (C)."""
    u, side, w = vessel_frame()
    step = float(np.diff(axes["z_mm"][:2])[0])
    # Flow is the same all along a straight tube, so cuts across its central 30 mm are
    # averaged (weighted by trust) to beat down speckle.
    a = np.arange(-VESSEL_RADIUS_MM - 3, VESSEL_RADIUS_MM + 3 + step, step)
    cuts = (
        VESSEL_CENTER_MM
        + np.arange(-15.0, 15.1, 1.0)[:, None, None, None] * u
        + a[None, :, None, None] * side
        + a[None, None, :, None] * w
    )
    through = np.nan_to_num(sample(velocity, axes, cuts) @ u)
    weight = np.nan_to_num(sample(trust(flow_power, residual), axes, cuts))
    lumen = np.sum(through * weight, 0) / np.maximum(weight.sum(0), 1e-30)

    fig = plt.figure(figsize=(13, 10), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.1])
    along = top.subplots()
    arrows = flow_cut(along, velocity, flow_power, residual, axes)
    top.colorbar(
        arrows, cax=along.inset_axes([1.015, 0, 0.018, 1]), label="measured speed (m/s)"
    )
    titled(
        along,
        "A   Along the vessel: measured (colour = speed) and true (white) flow",
        "Grey: power Doppler, the blood echo left after the clutter filter. Yellow: "
        f"vessel wall. One arrow = mean\nvelocity over a {POOL_MM:.0f} x {POOL_MM:.0f}"
        " mm block, drawn where the block is trusted; length grows with speed.",
    )

    end_on, profile = bottom.subplots(1, 2, width_ratios=[1, 1.35])
    end_on.grid(False)
    image = end_on.imshow(
        lumen.T,
        extent=[a[0], a[-1], a[-1], a[0]],
        cmap=SPEED_CMAP,
        vmin=0,
        vmax=PEAK_VELOCITY,
    )
    end_on.add_patch(
        plt.Circle((0, 0), VESSEL_RADIUS_MM, fill=False, color="white", lw=1.5)
    )
    end_on.set(xlabel="horizontal (mm)", ylabel="depth (mm)")
    titled(
        end_on,
        "B   Cross-section: measured speed",
        "White circle: vessel wall. Mean over the\ncentral 30 mm of tube.",
    )
    bottom.colorbar(image, ax=end_on, label="m/s", shrink=0.8)

    centre = len(a) // 2
    profile.axvspan(-VESSEL_RADIUS_MM, VESSEL_RADIUS_MM, color=COLORS["grid"], lw=0)
    profile.text(
        0, 1.33 * PEAK_VELOCITY, "inside the vessel", ha="center", color=COLORS["muted"]
    )
    true_profile = PEAK_VELOCITY * np.clip(1 - (a / VESSEL_RADIUS_MM) ** 2, 0, None)
    profile.plot(a, true_profile, color=COLORS["ink"], lw=2.5, label="true")
    profile.plot(
        a, lumen[:, centre], color=COLORS["blue"], label="measured, horizontal"
    )
    profile.plot(
        a, lumen[centre, :], color=COLORS["orange"], label="measured, in depth"
    )
    peak = 100 * lumen[centre, centre] / PEAK_VELOCITY
    profile.annotate(
        f"measured peak = {peak:.0f} % of the true peak",
        xy=(0, lumen[centre, centre]),
        xytext=(-6.8, 1.12 * PEAK_VELOCITY),
        arrowprops={"arrowstyle": "-", "color": COLORS["muted"], "lw": 0.8},
        color=COLORS["muted"],
    )
    titled(
        profile,
        "C   Velocity profile across the vessel",
        "Speed along the vessel through its axis, same mean as B. Flatter and\n"
        "lower than the true curve = a systematic error.",
    )
    profile.set(
        xlabel="distance from the vessel axis (mm)",
        ylabel="speed along the vessel (m/s)",
        ylim=(-0.1 * PEAK_VELOCITY, 1.4 * PEAK_VELOCITY),
    )
    profile.legend(loc="upper right")
    fig.suptitle(title, **SUPTITLE)
    return fig


def render_3d(velocity, flow_power, residual, voxels, title):
    """Trust-pooled 2 mm vectors in 3-D around the true vessel; returns the image."""
    block = tuple(int(round(SCORE_POOL_MM / s)) for s in voxel_step(voxels))
    centres, vectors, kept = kept_blocks(
        voxels, velocity, trust(flow_power, residual), block
    )
    arrows = pv.PolyData(centres[kept])
    arrows["velocity"] = vectors[kept]
    arrows["speed (m/s)"] = np.linalg.norm(vectors[kept], axis=-1)
    scene = pv.Plotter(off_screen=True, window_size=(1100, 850))
    scene.set_background("white")
    scene.add_mesh(
        pv.Box([v for k in "xyz" for v in TISSUE_BOX_MM[k]]).outline(),
        color="#191919",
        line_width=2,
    )
    scene.add_mesh(
        pv.Cylinder(
            VESSEL_CENTER_MM, FLOW_DIRECTION, VESSEL_RADIUS_MM, VESSEL_LENGTH_MM
        ),
        color="#9aa4b2",
        opacity=0.18,
    )
    scene.add_mesh(
        arrows.glyph(orient="velocity", scale="speed (m/s)", factor=6),
        scalars="speed (m/s)",
        clim=[0, PEAK_VELOCITY],
        cmap=SPEED_CMAP,
        scalar_bar_args={
            "title": "measured speed (m/s)",
            "color": "black",
            "vertical": True,
            "position_x": 0.84,
            "position_y": 0.25,
            "height": 0.5,
        },
    )
    scene.add_text(title, font_size=11, color="black")
    scene.show_grid(
        xtitle="x (mm)", ytitle="y (mm)", ztitle="depth z (mm)", color="black"
    )
    scene.camera.focal_point = VESSEL_CENTER_MM
    scene.camera.position = VESSEL_CENTER_MM + 150 * vessel_frame()[1] + [0, 0, -90]
    scene.camera.up = (0, 0, -1)
    scene.reset_camera()
    image = scene.screenshot(return_img=True)
    scene.close()
    return image


def probe_axes(ax, positions, title, caption):
    ax.grid(False)
    ax.scatter(*positions[:, :2].T, s=12, color=COLORS["faint"])
    edge = 1.08 * APERTURE_RADIUS_MM
    ax.set(
        aspect="equal",
        xlim=(-edge, edge),
        ylim=(-edge, edge),
        xlabel="x on the probe (mm)",
        ylabel="y on the probe (mm)",
    )
    titled(ax, title, caption)


# --- One figure per step. ---


def step1_figure(images, axes, positions, scatterers):
    fig, axs = plt.subplots(2, 2, figsize=(12, 11.5), layout="constrained")
    for ax, (name, image), caption in zip(
        axs[0],
        images.items(),
        (
            "4 caps fire one by one, all 252 listen. Point at 50 mm,\n"
            "seen from above. The bright copies are grating lobes.",
            "Same caps, same area, no repeated spacing: the copies\n"
            "spread into a low, even floor.",
        ),
    ):
        ax.grid(False)
        mesh = ax.pcolormesh(axes["x_mm"], axes["y_mm"], image.T, **DB_GRAY)
        ax.set(aspect="equal", xlabel="x (mm)", ylabel="y (mm)")
        titled(ax, f"{'AB'[name == 'spiral']}   Image of a point: {name}", caption)
    fig.colorbar(mesh, ax=axs[0], label="dB", shrink=0.8)
    blood, tissue = scatterers[-N_BLOOD:], scatterers[:-N_BLOOD]
    probe_axes(
        axs[1, 0],
        positions,
        "C   The probe and the vessel, from above",
        "Grey: the 252 caps on a golden-angle spiral.\nRed: blood scatterers, 50 mm below.",
    )
    axs[1, 0].scatter(*blood[:, :2].T, s=1, color=COLORS["red"], alpha=0.3)
    side = axs[1, 1]
    side.scatter(tissue[:, 0], tissue[:, 2], s=1, color=COLORS["faint"])
    side.scatter(blood[:, 0], blood[:, 2], s=1, color=COLORS["red"], alpha=0.3)
    side.plot(positions[:, 0], 0 * positions[:, 0], "|", color=COLORS["ink"], ms=8)
    side.annotate(
        "flow",
        xy=VESSEL_CENTER_MM[[0, 2]] + 12 * FLOW_DIRECTION[[0, 2]],
        xytext=VESSEL_CENTER_MM[[0, 2]],
        color=COLORS["ink"],
        arrowprops={"arrowstyle": "->", "lw": 2},
    )
    side.set(xlabel="x (mm)", ylabel="depth z (mm)", ylim=(75, -5), aspect="equal")
    titled(
        side,
        "D   Side view",
        "Black: the probe at z = 0. Grey: still tissue. Red: blood,\n"
        "65 deg from the beam, 0.5 m/s on the axis.",
    )
    return fig


def step2_figure(positions, layouts, windows, speeds, point_images):
    fig = plt.figure(figsize=(19, 12.5), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.15, 1])
    left, right = top.subfigures(1, 2, width_ratios=[1, 1.5])
    ax = left.subplots()
    probe_axes(
        ax,
        positions,
        "A   Where the caps fire",
        "Dashed: rings at 1/2 and 3/4 of the cap beam's radius\nat the vessel depth.",
    )
    for (name, caps), color, size in zip(
        layouts.items(), ("ink", "blue", "orange"), (60, 110, 40)
    ):
        ax.scatter(
            *positions[caps, :2].T,
            s=size,
            color=COLORS[color],
            label=name,
            edgecolor="white",
            zorder=3 - size / 100,
        )
    for radius in windows["rings"]:
        ax.add_patch(
            plt.Circle((0, 0), radius, fill=False, ls="--", color=COLORS["muted"])
        )
    ax.legend(loc="upper right", fontsize=8.5)

    bins = np.geomspace(0.01, 6, 50)
    rows = right.subplots(len(layouts), 1, sharex=True)
    for k, (row, name) in enumerate(zip(rows, layouts)):
        low, high = windows[name]
        row.axvspan(0.01, low, color=COLORS["red"], alpha=0.12, lw=0)
        row.axvspan(high, 6, color=COLORS["yellow"], alpha=0.18, lw=0)
        row.hist(speeds[name], bins, color=COLORS["blue"])
        below = 100 * np.mean(speeds[name] < low)
        on_axis = row.get_xaxis_transform()  # x in data, y in axes fraction
        row.text(
            0.012,
            0.92,
            f"{name}: {below:.0f} % below the cutoff",
            va="top",
            transform=on_axis,
            fontsize=9.5,
            fontweight="bold",
        )
        row.text(
            np.sqrt(0.01 * low),
            0.08,
            "removed with the tissue",
            ha="center",
            transform=on_axis,
            color=COLORS["red"],
            fontsize=8.5,
            bbox={"fc": "white", "ec": "none", "pad": 1.5},
            zorder=5,
        )
        row.text(
            np.sqrt(high * 6),
            0.08,
            "wraps (aliasing)",
            ha="center",
            transform=on_axis,
            color="#9a6a00",
            fontsize=8.5,
            bbox={"fc": "white", "ec": "none", "pad": 1.5},
            zorder=5,
        )
        row.set(xscale="log", xlim=(0.01, 6), yticks=[], ylabel="projections")
    rows[-1].set_xlabel("speed along one projection (m/s, log scale)")
    right.suptitle(
        "B   Which speeds can each design measure?  White band: measured.\n"
        "Blue: speeds the vessel core shows to each transmit-receive pair (paper estimate).",
        x=0.02,
        ha="left",
        fontsize=11.5,
        fontweight="bold",
    )

    axs = bottom.subplots(1, len(point_images), sharey=True)
    for ax, (name, (x, z, envelope)) in zip(axs, point_images.items()):
        ax.grid(False)
        image = 20 * np.log10(envelope / envelope.max() + 1e-6)
        ax.imshow(
            image.T, extent=[x[0], x[-1], z[-1], z[0]], **{**DB_GRAY, "vmin": -30}
        )
        ax.plot(0, 50, "+", ms=16, mew=1.5, color=COLORS["yellow"])
        _, k = np.unravel_index(envelope.argmax(), envelope.shape)
        ax.set(xlabel="x (mm)", title=f"{name}: peak at {z[k]:.1f} mm")
    axs[0].set_ylabel("depth z (mm)")
    bottom.suptitle(
        "C   Can caps fire together as one source?  Image of a point at 50 mm "
        "(yellow +), 30 dB.\nThe group is delayed to diverge from one point behind it, "
        "and the beamformer assumes that point. The caps' waves\nonly agree along each "
        "cap's own ray, so elsewhere the echo comes late: the point lands 1-2 mm deep.",
        x=0.02,
        ha="left",
        fontsize=11.5,
        fontweight="bold",
    )
    return fig


def step3_figure(timeline, bmode, slow_time):
    fig, axs = plt.subplots(1, 3, figsize=(19, 5.8), layout="constrained")
    for row, (name, (n_caps, frames)) in enumerate(timeline.items()):
        times = np.arange(n_caps * frames) / PRF_EMISSION * 1e3
        colors = [
            COLORS["blue"] if (k // n_caps) % 2 else COLORS["orange"]
            for k in range(len(times))
        ]
        axs[0].scatter(times, 0 * times + row, marker="|", s=200, c=colors)
        axs[0].text(
            0,
            row - 0.32,
            f"{name}: frame = {n_caps} emissions, Doppler PRF "
            f"{PRF_EMISSION / n_caps / 1e3:.2f} kHz, packet {times[-1] + 0.1:.1f} ms",
            fontsize=9,
        )
    axs[0].set(xlabel="time (ms)", ylim=(len(timeline) - 0.5, -0.7), yticks=[])
    axs[0].legend(
        handles=[
            plt.Line2D([], [], marker="|", ls="", ms=12, color=COLORS[c], label=label)
            for c, label in (
                ("orange", "frames 1, 3, 5, ..."),
                ("blue", "frames 2, 4, 6, ..."),
            )
        ],
        loc="lower right",
    )
    titled(
        axs[0],
        "A   The emissions of one Doppler packet",
        "One tick = one emission (10 kHz): the firing caps transmit, all 252 caps\n"
        "record. One frame = one emission per firing cap; colours tell frames apart.",
    )
    image, x_mm, z_mm = bmode
    axs[1].grid(False)
    axs[1].imshow(image.T, extent=[x_mm[0], x_mm[-1], z_mm[-1], z_mm[0]], **DB_GRAY)
    x, z = np.meshgrid(x_mm, z_mm, indexing="ij")
    across = along_and_across(np.stack([x, 0 * x, z], axis=-1))[1]
    axs[1].contour(x_mm, z_mm, across.T, [VESSEL_RADIUS_MM], colors=COLORS["yellow"])
    axs[1].set(xlabel="x (mm)", ylabel="depth z (mm)", aspect="equal")
    titled(
        axs[1],
        "B   One frame (B-mode, y = 0)",
        "4 central caps summed, 40 dB. Yellow: the vessel wall in this\n"
        "plane. Blood echoes 10 dB below tissue, but speckle hides it.",
    )
    t_us, traces = slow_time
    scale = 0.45 / np.abs(traces).max()
    for k, trace in enumerate(traces):
        axs[2].plot(t_us, k + scale * trace, color=COLORS["faint"], lw=1.6)
        change = scale * (trace - traces.mean(0))
        axs[2].plot(t_us, k + change, color=COLORS["red"], lw=1.2)
    axs[2].set(
        xlabel="time after the emission (us)", ylabel="frame", ylim=(len(traces), -1)
    )
    titled(
        axs[2],
        "C   One cap's echo, frame after frame",
        "Grey: the raw echo, almost the same in every frame (still tissue).\n"
        "Red: what changes from frame to frame: the moving blood.",
    )
    return fig


def step3_velocity_figure(raw, blood, prf, echo_frequency, truth):
    """From one voxel's echo over the packet to one velocity: tissue removal, phase
    turn, and Kasai's R(1). `raw` and `blood`: complex IQ per frame, before and after
    the clutter filter; `truth`: the true velocity along this voxel's direction."""
    fig, axs = plt.subplots(1, 3, figsize=(19, 6.2), layout="constrained")
    frames = np.arange(len(raw))
    peak = np.abs(raw).max()
    raw, blood = raw / peak, blood / peak  # unitless: only shapes and angles matter
    for iq, color, name in (
        (raw, COLORS["faint"], "raw echo"),
        (blood, COLORS["red"], "blood only"),
    ):
        axs[0].plot(iq.real, iq.imag, "o-", color=color, ms=7, label=name)
        for k, value in enumerate(iq):
            axs[0].annotate(
                str(k + 1),
                (value.real, value.imag),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=8,
                color=color,
            )
    mean = raw.mean()
    axs[0].annotate(
        "",
        (mean.real, mean.imag),
        (0, 0),
        arrowprops={"arrowstyle": "-|>", "color": COLORS["muted"]},
    )
    axs[0].text(
        mean.real / 2,
        mean.imag / 2,
        " still tissue\n (the mean)",
        color=COLORS["muted"],
    )
    axs[0].axhline(0, color=COLORS["faint"], lw=0.8)
    axs[0].axvline(0, color=COLORS["faint"], lw=0.8)
    axs[0].set(
        xlabel="in phase I (normalized)",
        ylabel="quadrature Q (normalized)",
        aspect="equal",
    )
    axs[0].legend(loc="lower right")
    titled(
        axs[0],
        "A   One voxel, frame after frame",
        "Each dot: the voxel's IQ value in one frame (number = frame).\n"
        "Subtracting the mean removes the tissue; the blood turns around 0.",
    )
    phase = np.unwrap(np.angle(blood))
    r1 = np.mean(np.conj(blood[:-1]) * blood[1:])
    axs[1].plot(frames + 1, np.degrees(phase), "o-", color=COLORS["red"], ms=7)
    fitted = phase[0] + np.angle(r1) * frames
    axs[1].plot(
        frames + 1,
        np.degrees(fitted),
        "--",
        color=COLORS["ink"],
        label=f"mean turn: {np.degrees(np.angle(r1)):.0f} deg per frame",
    )
    axs[1].set(xlabel="frame", ylabel="phase of the blood echo (deg)")
    axs[1].legend(loc="best")
    titled(
        axs[1],
        "B   The phase turns frame after frame",
        "Moving blood changes the round trip between two frames, so the\n"
        "phase moves by about the same step each frame (speckle adds wobble).",
    )
    products = np.conj(blood[:-1]) * blood[1:]
    scale = 1 / np.abs(products).max()
    for product in products * scale:
        axs[2].annotate(
            "",
            (product.real, product.imag),
            (0, 0),
            arrowprops={"arrowstyle": "-|>", "color": COLORS["faint"]},
        )
    axs[2].annotate(
        "",
        (r1.real * scale, r1.imag * scale),
        (0, 0),
        arrowprops={"arrowstyle": "-|>", "color": COLORS["red"], "lw": 3},
    )
    velocity = -C_SOUND * prf / (4 * np.pi * echo_frequency) * np.angle(r1)
    axs[2].text(
        -1.05,
        -1.25,
        f"R(1) angle = {np.degrees(np.angle(r1)):.0f} deg\n"
        f"v = -c PRF angle / (4 pi f) = {velocity:.2f} m/s\n"
        f"true speed along this direction: {truth:.2f} m/s",
        fontsize=10,
        family="monospace",
    )
    axs[2].set(
        xlim=(-1.1, 1.1),
        ylim=(-1.4, 1.1),
        aspect="equal",
        xlabel="real",
        ylabel="imaginary",
    )
    titled(
        axs[2],
        "C   Kasai: average the turns, then read the angle",
        "Grey: frame n+1 x conj(frame n), one per frame pair. Red: their\n"
        "mean R(1), strong pairs weigh more. Its angle is the velocity.",
    )
    fig.suptitle(
        "From the echo of one voxel to one velocity (4 central caps, 8 frames)",
        **SUPTITLE,
    )
    return fig


def projection_scheme(ax, positions, petal_masks, source, palette):
    """Side view (x, depth) of how one voxel gets several projections of one velocity."""
    point = VESSEL_CENTER_MM[[0, 2]]
    ax.grid(False)
    ax.plot(positions[:, 0], 0 * positions[:, 0], "|", color=COLORS["faint"], ms=8)
    a_tx = unit(point - source[[0, 2]])
    velocity = 22 * unit(FLOW_DIRECTION[[0, 2]])
    ax.annotate(
        "",
        point + velocity,
        point,
        arrowprops={"arrowstyle": "-|>", "lw": 2.5, "color": COLORS["red"]},
    )
    ax.text(*(point + velocity + [1, 2]), "v", color=COLORS["red"], fontsize=13)
    ax.plot(*source[[0, 2]], "*", ms=16, color=COLORS["red"])
    ax.text(source[0] + 2, -3, "TX source", color=COLORS["red"])
    for k in (0, 1, 3):  # the centre and the +-x petals lie in this plane
        receiver = positions[petal_masks[k]].mean(axis=0)[[0, 2]]
        ax.plot(*receiver, "o", ms=10, color=palette[k])
        ax.plot(*np.transpose([receiver, point]), ls=":", color=palette[k], lw=1)
        d = (a_tx + unit(point - receiver)) / 2
        ax.annotate(
            "",
            point - 30 * d,
            point,
            arrowprops={"arrowstyle": "-|>", "lw": 1.8, "color": palette[k]},
        )
        shadow = point - 30 * d * np.dot(d, -velocity / 30) / np.dot(d, d)
        ax.plot(
            *np.transpose([point + velocity, shadow]), ls="--", lw=0.8, color=palette[k]
        )
    ax.plot(*np.transpose([source[[0, 2]], point]), ls=":", color=COLORS["red"], lw=1)
    ax.text(
        -48,
        70,
        "Each receive group k sees the voxel along d_k = (a_tx + a_rx,k) / 2:\n"
        "Kasai measures m_k = v . d_k (dashed: the projection of v on d_k).\n"
        "Five groups, three unknowns: stack the five equations,\n"
        "   [d_1; d_2; ...; d_5] v = [m_1; m_2; ...; m_5],\n"
        "and solve for v = (vx, vy, vz) by least squares, each row\n"
        "weighted by its blood echo power. (+-y petals: out of the page.)",
        fontsize=9,
        va="top",
        color=COLORS["ink"],
        family="monospace",
    )
    ax.set(
        xlabel="x (mm)",
        ylabel="depth z (mm)",
        xlim=(-52, 52),
        ylim=(98, -8),
        aspect="equal",
    )
    titled(
        ax,
        "B   One voxel, several projections",
        "Side view through the vessel centre. Arrows from the voxel: d_k,\n"
        "the direction each receive group measures along (drawn reversed).",
    )


def step4_figure(
    positions, petal_masks, source, maps, velocity, flow_power, residual, axes
):
    palette = [COLORS[k] for k in ("ink", "blue", "orange", "aqua", "violet")]
    fig = plt.figure(figsize=(15, 20), layout="constrained")
    top, middle, bottom = fig.subfigures(3, 1, height_ratios=[1.1, 1.1, 0.8])
    left, right = top.subplots(1, 2, width_ratios=[1, 1.25])
    probe_axes(
        left,
        positions,
        "A   Five receive groups",
        "The centre and four outer petals. Each group\nhears the blood from its own angle.",
    )
    for k, mask in enumerate(petal_masks):
        left.scatter(*positions[mask, :2].T, s=22, color=palette[k])
    projection_scheme(right, positions, petal_masks, source, palette)
    s, t, _ = vessel_cut(float(np.diff(axes["z_mm"][:2])[0]))
    grid = middle.subplots(3, 2, sharex=True, sharey=True)
    for k, (ax, (name, image)) in enumerate(zip(grid.T.flat, maps.items())):
        ax.grid(False)
        shown = ax.imshow(
            image.T,
            extent=[s[0], s[-1], t[-1], t[0]],
            cmap="RdBu_r",
            vmin=-0.35,
            vmax=0.35,
        )
        ax.set_title(name, fontsize=9.5, color=([COLORS["muted"]] + palette)[k])
    for ax in grid[-1]:
        ax.set_xlabel("along the vessel (mm)")
    middle.colorbar(
        shown, ax=middle.axes, label="projected speed m_k (m/s)", shrink=0.6
    )
    middle.suptitle(
        "C   The speed each group measures, cut along the vessel (blank: no blood echo)",
        x=0.02,
        ha="left",
        fontsize=11.5,
        fontweight="bold",
    )
    ax = bottom.subplots()
    arrows = flow_cut(ax, velocity, flow_power, residual, axes)
    bottom.colorbar(arrows, ax=ax, label="measured speed (m/s)", shrink=0.8)
    titled(
        ax,
        "D   The five projections fitted into one vector per voxel",
        "Colour arrows: measured; white: true. Grey: power Doppler. Yellow: vessel wall.",
    )
    return fig


def step5_figure(designs, axes):
    fig, axs = plt.subplots(4, 2, figsize=(16, 15), layout="constrained")
    for ax, (title, estimate, numbers) in zip(axs.flat, designs):
        arrows = flow_cut(ax, *estimate, axes, pool_mm=(2 * POOL_MM, POOL_MM))
        titled(
            ax,
            title,
            f"random {numbers['random']:.0f} %   systematic "
            f"{numbers['systematic']:.0f} %   precision {numbers['precision']:.0f} %",
        )
        ax.set(xlabel="", ylabel="")
    legend = axs.flat[-1]
    legend.set_axis_off()
    legend.text(
        0.0,
        1.0,
        "How to read each cut\n\n"
        "The plane holds the vessel axis (left to right) and the depth\n"
        "direction (top to bottom), in mm. Grey: power Doppler.\n"
        "Yellow: vessel wall. White: true flow. Colour arrows: measured\n"
        "flow, one per 2 mm (along) x 1 mm (across) block.\n\n"
        "Errors in % of the 0.5 m/s peak, vessel core, with receiver noise.\n"
        "Random: spread of the lateral velocity. Systematic: length of\n"
        "the mean error vector. Precision: shown arrows on real flow.",
        va="top",
        fontsize=10,
        color=COLORS["muted"],
    )
    cax = legend.inset_axes([0.0, 0.18, 0.9, 0.07])
    fig.colorbar(
        arrows, cax=cax, orientation="horizontal", label="measured speed (m/s)"
    )
    fig.suptitle(
        "From the simplest to the best design, one change at a time", **SUPTITLE
    )
    return fig


def step5_numbers_figure(scores):
    """Every number behind the ranking: per component, per third of the tube."""
    names = [f"design {k + 1}" for k in range(len(scores))]
    rows = np.arange(len(scores))
    fig, axs = plt.subplots(2, 2, figsize=(16, 11), layout="constrained")
    colors = [COLORS[c] for c in ("blue", "orange", "aqua")]
    for ax, key, title, caption in [
        (
            axs[0, 0],
            "random xyz",
            "A   Random error per component",
            "Spread of each velocity component around its own mean (vessel core).\n"
            "vz is the depth component: Doppler measures it best.",
        ),
        (
            axs[0, 1],
            "bias xyz",
            "B   Mean error per component (signed)",
            "Measured minus true, averaged over the vessel core. Negative = the\n"
            "component reads too slow. The systematic error is the length of this vector.",
        ),
    ]:
        for k, (label, color) in enumerate(zip(("vx", "vy", "vz"), colors)):
            values = [s[key][k] for s in scores.values()]
            ax.bar(rows + (k - 1) * 0.27, values, 0.27, color=color, label=label)
        ax.axhline(0, color=COLORS["ink"], lw=0.8)
        ax.set(xticks=rows, xticklabels=names, ylabel="% of the peak speed")
        ax.legend(ncols=3, loc="upper right")
        titled(ax, title, caption)
    thirds = ("shallow", "middle", "deep")
    errors = np.array(
        [[*s["random thirds"], *s["systematic thirds"]] for s in scores.values()]
    )
    detection = np.array([[s["precision"], s["recall"]] for s in scores.values()])
    for ax, table, columns, cmap, label, title, caption in [
        (
            axs[1, 0],
            errors,
            [f"random\n{t}" for t in thirds] + [f"systematic\n{t}" for t in thirds],
            "magma_r",
            "% of the peak speed (lower is better)",
            "C   Errors along the tube",
            "The tube dips from 39 mm (shallow end) to 61 mm (deep end).\n"
            "Each third scored on its own.",
        ),
        (
            axs[1, 1],
            detection,
            ["precision", "recall"],
            "viridis",
            "% (higher is better)",
            "D   Detection",
            "Precision: shown arrows on real flow.\nRecall: share of the vessel shown.",
        ),
    ]:
        ax.grid(False)
        image = ax.imshow(table, cmap=cmap, aspect="auto")
        for (i, j), value in np.ndenumerate(table):
            light = (
                image.norm(value) > 0.5
                if cmap == "magma_r"
                else image.norm(value) < 0.5
            )
            ax.text(
                j,
                i,
                f"{value:.0f}",
                ha="center",
                va="center",
                color="white" if light else COLORS["ink"],
            )
        ax.set(
            xticks=range(len(columns)),
            xticklabels=columns,
            yticks=rows,
            yticklabels=names,
        )
        fig.colorbar(image, ax=ax, label=label, shrink=0.9)
        titled(ax, title, caption)
    fig.suptitle(
        "The numbers behind the seven designs (with receiver noise)", **SUPTITLE
    )
    return fig


def step5_designs_figure(positions, designs):
    """One sketch per design: which caps fire (TX), how their images are combined,
    which groups listen (RX), and the emission x cap sign matrix of one frame."""
    fig, axs = plt.subplots(2, 4, figsize=(20, 12.5), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.25)
    for ax, d in zip(axs.flat, designs):
        probe_axes(ax, positions, d["title"], d["caption"])
        ax.set(xlabel="", ylabel="")
        ax.add_patch(
            plt.Circle(
                (0, 0), APERTURE_RADIUS_MM / 2, color=COLORS["ink"], alpha=0.07, lw=0
            )
        )
        for k in range(d["sectors"]):
            centre = 360 * k / d["sectors"]
            ax.add_patch(
                Wedge(
                    (0, 0),
                    APERTURE_RADIUS_MM,
                    centre - 45,
                    centre + 45,
                    width=APERTURE_RADIUS_MM / 2,
                    alpha=0.08,
                    color=plt.get_cmap("tab10")(k),
                )
            )
        ax.scatter(
            *positions[d["caps"], :2].T,
            s=140,
            marker="*",
            color=COLORS["red"],
            edgecolor="white",
            zorder=3,
        )
        ax.text(
            0.02,
            0.02,
            "SUM  +" if d["summed"] else "APART  x",
            transform=ax.transAxes,
            fontsize=13,
            fontweight="bold",
            color=COLORS["blue"] if d["summed"] else COLORS["orange"],
        )
        inset = ax.inset_axes([0.74, 0.72, 0.26, 0.26])
        n = len(d["caps"])
        signs = hadamard(n) if d["coded"] else np.eye(n)
        inset.imshow(signs, cmap="bwr", vmin=-1, vmax=1)
        inset.set(xticks=[], yticks=[], xlabel="cap", ylabel="emission")
        inset.set_title("+-1 signs" if d["coded"] else "one cap each", fontsize=8.5)
    legend = axs.flat[-1]
    legend.set_axis_off()
    legend.text(
        0,
        1,
        "How to read each sketch\n\n"
        "Grey dots: the 252 caps. Red stars: the caps that fire (TX).\n"
        "Shaded: the receive groups (RX), the centre disc and the\n"
        "outer petals; overlapping petals share caps.\n\n"
        "Small matrix: the sign each cap gets in each emission of\n"
        "one frame. Diagonal: one cap per emission. Red/blue:\n"
        "Hadamard code, every cap fires every time, +1 or -1,\n"
        "decoded afterwards into one image per cap.\n\n"
        "SUM +: the cap images are added into one image before\n"
        "the receive groups (lower floor, fewer projections).\n"
        "APART x: each cap image is its own projection.",
        va="top",
        fontsize=10.5,
        color=COLORS["muted"],
    )
    fig.suptitle(
        "The seven designs: what fires, what listens, how it is combined", **SUPTITLE
    )
    return fig


def step6_figure(scores, control, image_3d):
    fig, axs = plt.subplots(
        1, 3, figsize=(21, 6.5), layout="constrained", width_ratios=[1, 1, 1.3]
    )
    number = np.arange(1, len(scores) + 1)
    for ax, metrics in zip(axs, (("random", "systematic"), ("precision", "recall"))):
        for metric, color, shift in zip(metrics, ("blue", "orange"), (-16, 10)):
            values = [s[metric] for s in scores.values()]
            ax.plot(number, values, "o-", color=COLORS[color], ms=8)
            ax.annotate(
                metric,
                (2, values[1]),
                xytext=(0, shift),
                ha="center",
                textcoords="offset points",
                color=COLORS[color],
            )
        ax.set(xticks=number, xlabel="design", xlim=(0.6, len(number) + 0.4))
    axs[0].plot(number[-1], control, "s", mfc="none", ms=11, color=COLORS["orange"])
    axs[0].annotate(
        "two 8-frame maps\naveraged",
        (number[-1], control),
        xytext=(-60, 22),
        textcoords="offset points",
        ha="center",
        fontsize=8.5,
        color=COLORS["muted"],
    )
    axs[0].set(ylabel="% of the peak speed", ylim=(0, None))
    axs[1].set(ylabel="%", ylim=(0, 105))
    titled(
        axs[0],
        "A   Errors in the vessel core",
        "Lower is better. Square: design 7's frames processed as two\n"
        "8-frame maps, then averaged.",
    )
    titled(
        axs[1],
        "B   Detection",
        "Precision: shown arrows on real flow. Recall: share of\nthe vessel shown. Higher is better.",
    )
    axs[2].imshow(image_3d[60:])
    axs[2].set_axis_off()
    axs[2].set_title("C   Design 7 in 3-D: grey tube = true vessel", loc="left")
    return fig
