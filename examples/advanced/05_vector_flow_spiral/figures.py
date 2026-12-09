"""
The figures of the six steps.

Nothing here simulates, beamforms or scores: the step scripts do the acoustics and
`scoring.py` checks them against the known flow. First the look shared by every
figure, then the shared panels, then one figure function per step.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.patches import Wedge
from scipy.linalg import hadamard

sys.path.append(str(Path(__file__).parents[1]))
from config import SAVE_FIG, fig_folder  # noqa: E402

from scoring import (  # noqa: E402
    POOL_MM,
    block_size,
    kept_blocks,
    sample,
    trust,
    vessel_cut,
)
from settings import FIGURE_SUFFIX, N_BLOOD  # noqa: E402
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
    unit,
    vessel_frame,
)

# %% The look shared by every figure.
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
CAPTION = {"va": "bottom", "fontsize": 9, "color": COLORS["muted"]}
SUPTITLE = {"x": 0.01, "ha": "left", "fontsize": 14, "fontweight": "bold"}
DB_GRAY = {"cmap": "gray", "vmin": -40, "vmax": 0}  # B-mode images, 40 dB


def titled(ax, title, caption):
    """Bold title with a plain caption under it saying how to read the panel."""
    ax.set_title(title, pad=8 + 13 * (caption.count("\n") + 1))
    ax.text(0, 1.012, caption, transform=ax.transAxes, **CAPTION)


def save(fig, name):
    if SAVE_FIG:
        fig.savefig(FIG_FOLDER / f"{name}{FIGURE_SUFFIX}.png", dpi=130)
        plt.close(fig)
    else:
        plt.show()


# %% Shared panels: the flow on a cut through the vessel, the probe from above.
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


def _mean_cross_section(velocity, flow_power, residual, axes):
    """Speed along the vessel on a square cut across it, averaged (weighted by trust)
    over the central 30 mm: the flow is the same all along a straight tube."""
    u, side, w = vessel_frame()
    step = float(np.diff(axes["z_mm"][:2])[0])
    a = np.arange(-VESSEL_RADIUS_MM - 3, VESSEL_RADIUS_MM + 3 + step, step)
    cuts = (
        VESSEL_CENTER_MM
        + np.arange(-15.0, 15.1, 1.0)[:, None, None, None] * u
        + a[None, :, None, None] * side
        + a[None, None, :, None] * w
    )
    through = np.nan_to_num(sample(velocity, axes, cuts) @ u)
    weight = np.nan_to_num(sample(trust(flow_power, residual), axes, cuts))
    return a, np.sum(through * weight, 0) / np.maximum(weight.sum(0), 1e-30)


def _along_panel(subfig, velocity, flow_power, residual, axes):
    along = subfig.subplots()
    arrows = flow_cut(along, velocity, flow_power, residual, axes)
    subfig.colorbar(
        arrows, cax=along.inset_axes([1.015, 0, 0.018, 1]), label="measured speed (m/s)"
    )
    titled(
        along,
        "A   Along the vessel: measured (colour = speed) and true (white) flow",
        "Grey: power Doppler, the blood echo left after the clutter filter. Yellow: "
        f"vessel wall. One arrow = mean\nvelocity over a {POOL_MM:.0f} x {POOL_MM:.0f}"
        " mm block, drawn where the block is trusted; length grows with speed.",
    )


def _end_on_panel(subfig, ax, a, lumen):
    ax.grid(False)
    image = ax.imshow(
        lumen.T,
        extent=[a[0], a[-1], a[-1], a[0]],
        cmap=SPEED_CMAP,
        vmin=0,
        vmax=PEAK_VELOCITY,
    )
    ax.add_patch(
        plt.Circle((0, 0), VESSEL_RADIUS_MM, fill=False, color="white", lw=1.5)
    )
    ax.set(xlabel="horizontal (mm)", ylabel="depth (mm)")
    titled(
        ax,
        "B   Cross-section: measured speed",
        "White circle: vessel wall. Mean over the\ncentral 30 mm of tube.",
    )
    subfig.colorbar(image, ax=ax, label="m/s", shrink=0.8)


def _profile_panel(ax, a, lumen):
    centre = len(a) // 2
    ax.axvspan(-VESSEL_RADIUS_MM, VESSEL_RADIUS_MM, color=COLORS["grid"], lw=0)
    ax.text(
        0, 1.33 * PEAK_VELOCITY, "inside the vessel", ha="center", color=COLORS["muted"]
    )
    true_profile = PEAK_VELOCITY * np.clip(1 - (a / VESSEL_RADIUS_MM) ** 2, 0, None)
    ax.plot(a, true_profile, color=COLORS["ink"], lw=2.5, label="true")
    ax.plot(a, lumen[:, centre], color=COLORS["blue"], label="measured, horizontal")
    ax.plot(a, lumen[centre, :], color=COLORS["orange"], label="measured, in depth")
    peak = 100 * lumen[centre, centre] / PEAK_VELOCITY
    ax.annotate(
        f"measured peak = {peak:.0f} % of the true peak",
        xy=(0, lumen[centre, centre]),
        xytext=(-6.8, 1.12 * PEAK_VELOCITY),
        arrowprops={"arrowstyle": "-", "color": COLORS["muted"], "lw": 0.8},
        color=COLORS["muted"],
    )
    titled(
        ax,
        "C   Velocity profile across the vessel",
        "Speed along the vessel through its axis, same mean as B. Flatter and\n"
        "lower than the true curve = a systematic error.",
    )
    ax.set(
        xlabel="distance from the vessel axis (mm)",
        ylabel="speed along the vessel (m/s)",
        ylim=(-0.1 * PEAK_VELOCITY, 1.4 * PEAK_VELOCITY),
    )
    ax.legend(loc="upper right")


def slices_figure(velocity, flow_power, residual, axes, title):
    """Longitudinal cut with arrows (A), the lumen seen end-on (B), the profile (C)."""
    a, lumen = _mean_cross_section(velocity, flow_power, residual, axes)
    fig = plt.figure(figsize=(13, 10), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.1])
    _along_panel(top, velocity, flow_power, residual, axes)
    end_on, profile = bottom.subplots(1, 2, width_ratios=[1, 1.35])
    _end_on_panel(bottom, end_on, a, lumen)
    _profile_panel(profile, a, lumen)
    fig.suptitle(title, **SUPTITLE)
    return fig


def render_3d(velocity, flow_power, residual, voxels, title):
    """Trust-pooled 2 mm vectors in 3-D around the true vessel; returns the image."""
    block = block_size(voxels)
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
    ax.scatter(*positions[:, :2].T, s=20, color=COLORS["faint"])
    edge = 1.08 * APERTURE_RADIUS_MM
    ax.set(
        aspect="equal",
        xlim=(-edge, edge),
        ylim=(-edge, edge),
        xlabel="x on the probe (mm)",
        ylabel="y on the probe (mm)",
    )
    titled(ax, title, caption)


# %% Step 1: point images through the grid and the spiral, and the phantom.
def step1_figure(images, axes, positions, scatterers):
    """A, B: a point through the grid and the spiral. C, D: the phantom, top and side."""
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


# %% Step 2: the transmit designs on paper.
def _firing_caps_panel(ax, positions, layouts, rings):
    probe_axes(
        ax,
        positions,
        "A   Where the caps fire",
        "Dashed: rings at 1/2 and 3/4 of the cap beam.",
    )
    for (name, caps), color, size in zip(
        layouts.items(), ("ink", "blue", "orange"), (70, 120, 45)
    ):
        ax.scatter(
            *positions[caps, :2].T,
            s=size,
            color=COLORS[color],
            label=name,
            edgecolor="white",
            zorder=3 - size / 100,
        )
    for radius in rings:
        ax.add_patch(
            plt.Circle((0, 0), radius, fill=False, ls="--", color=COLORS["muted"])
        )
    ax.set(xlabel="x (mm)", ylabel="y (mm)")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        ncols=3,
        fontsize=8,
        handletextpad=0.1,
        columnspacing=0.6,
    )


def _speed_windows_panel(subfig, names, windows, speeds):
    """One histogram per design: projected speeds against its measurable window."""
    bins = np.geomspace(0.01, 6, 50)
    rows = subfig.subplots(len(names), 1, sharex=True)
    for row, name in zip(rows, names):
        low, high = windows[name]
        row.grid(False)
        row.axvspan(0.01, low, color=COLORS["red"], alpha=0.12, lw=0)
        row.axvspan(high, 6, color=COLORS["yellow"], alpha=0.18, lw=0)
        row.hist(speeds[name], bins, color=COLORS["blue"])
        row.spines["left"].set_visible(False)
        row.set(xscale="log", xlim=(0.01, 6), yticks=[])
        below = 100 * np.mean(speeds[name] < low)
        row.set_title(f"{name}: {below:.0f} % lost below the cutoff", fontsize=9.5)
    on_axis = rows[0].get_xaxis_transform()  # x in data, y in axes fraction
    for x, label, color in (
        (0.02, "removed with\nthe tissue", COLORS["red"]),
        (2.5, "wraps\n(aliasing)", "#9a6a00"),
    ):
        rows[0].text(
            x,
            0.55,
            label,
            ha="center",
            va="center",
            transform=on_axis,
            color=color,
            fontsize=8.5,
        )
    rows[-1].set_xlabel("speed along one projection (m/s)")
    subfig.suptitle(
        "B   Which speeds each design can measure\n",
        x=0.0,
        ha="left",
        fontsize=11.5,
        fontweight="bold",
    )
    subfig.text(
        0.0,
        0.955,
        "Blue: speeds the vessel core shows to each TX-RX pair. White band: measured.",
        transform=subfig.transSubfigure,
        **{**CAPTION, "va": "top"},
    )


def _fired_together_panel(subfig, point_images):
    axs = subfig.subplots(1, len(point_images), sharey=True)
    for ax, (name, (x, z, envelope)) in zip(axs, point_images.items()):
        ax.grid(False)
        image = 20 * np.log10(envelope / envelope.max() + 1e-6)
        ax.imshow(
            image.T, extent=[x[0], x[-1], z[-1], z[0]], **{**DB_GRAY, "vmin": -30}
        )
        ax.plot(0, 50, "+", ms=14, mew=1.5, color=COLORS["yellow"])
        _, k = np.unravel_index(envelope.argmax(), envelope.shape)
        ax.set(xlabel="x (mm)")
        ax.set_title(f"{name}: {z[k]:.1f} mm", fontsize=10)
    axs[0].set_ylabel("depth z (mm)")
    subfig.suptitle(
        "C   Can caps fire together as one source?  A point at 50 mm (yellow +)",
        x=0.01,
        ha="left",
        fontsize=11.5,
        fontweight="bold",
    )


def step2_figure(positions, layouts, windows, speeds, point_images):
    """A: the firing caps of each design. B: their speed windows. C: caps fired together."""
    fig = plt.figure(figsize=(10, 7.4), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.2, 0.8])
    left, right = top.subfigures(1, 2, width_ratios=[1, 1.25])
    _firing_caps_panel(left.subplots(), positions, layouts, windows["rings"])
    _speed_windows_panel(right, list(layouts), windows, speeds)
    _fired_together_panel(bottom, point_images)
    return fig


# %% Step 3: the acquisition, and one echo followed to a velocity.
def _timeline_panel(ax, timeline):
    for row, (name, (n_caps, frames)) in enumerate(timeline.items()):
        times = np.arange(n_caps * frames) / PRF_EMISSION * 1e3
        colors = [
            COLORS["blue"] if (k // n_caps) % 2 else COLORS["orange"]
            for k in range(len(times))
        ]
        ax.scatter(times, 0 * times + row, marker="|", s=200, c=colors)
        ax.text(
            0,
            row - 0.32,
            f"{name}: frame = {n_caps} emissions, Doppler PRF "
            f"{PRF_EMISSION / n_caps / 1e3:.2f} kHz, packet {times[-1] + 0.1:.1f} ms",
            fontsize=9,
        )
    ax.set(xlabel="time (ms)", ylim=(len(timeline) - 0.5, -0.7), yticks=[])
    ax.legend(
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
        ax,
        "A   The emissions of one Doppler packet",
        "One tick = one emission (10 kHz): the firing caps transmit, all 252 caps\n"
        "record. One frame = one emission per firing cap; colours tell frames apart.",
    )


def _bmode_panel(ax, bmode):
    image, x_mm, z_mm = bmode
    ax.grid(False)
    ax.imshow(image.T, extent=[x_mm[0], x_mm[-1], z_mm[-1], z_mm[0]], **DB_GRAY)
    x, z = np.meshgrid(x_mm, z_mm, indexing="ij")
    across = along_and_across(np.stack([x, 0 * x, z], axis=-1))[1]
    ax.contour(x_mm, z_mm, across.T, [VESSEL_RADIUS_MM], colors=COLORS["yellow"])
    ax.set(xlabel="x (mm)", ylabel="depth z (mm)", aspect="equal")
    titled(
        ax,
        "B   One frame (B-mode, y = 0)",
        "4 central caps compounded, 40 dB. Yellow: the vessel wall in this\n"
        "plane. Blood echoes 10 dB below tissue, but speckle hides it.",
    )


def _slow_time_panel(ax, slow_time):
    t_us, traces = slow_time
    scale = 0.45 / np.abs(traces).max()
    for k, trace in enumerate(traces):
        ax.plot(t_us, k + scale * trace, color=COLORS["faint"], lw=1.6)
        change = scale * (trace - traces.mean(0))
        ax.plot(t_us, k + change, color=COLORS["red"], lw=1.2)
    ax.set(
        xlabel="time after the emission (us)", ylabel="frame", ylim=(len(traces), -1)
    )
    titled(
        ax,
        "C   One cap's echo, frame after frame",
        "Grey: the raw echo, almost the same in every frame (still tissue).\n"
        "Red: what changes from frame to frame: the moving blood.",
    )


def step3_figure(timeline, bmode, slow_time):
    """A: emission timing. B: one beamformed frame. C: one cap's echo over the packet."""
    fig, axs = plt.subplots(1, 3, figsize=(19, 5.8), layout="constrained")
    _timeline_panel(axs[0], timeline)
    _bmode_panel(axs[1], bmode)
    _slow_time_panel(axs[2], slow_time)
    return fig


def _raw_echo_panel(ax, depth_mm, rf):
    for trace in rf:
        ax.plot(depth_mm, trace, color=COLORS["faint"], lw=1.2)
    ax.plot(depth_mm, rf.mean(axis=0), color=COLORS["ink"], lw=2.2)
    ax.set(xlabel="depth (mm)", yticks=[], ylim=(-1.1, 1.1))
    titled(ax, "A   Raw echo, 8 frames", "Grey: each frame. Black: their mean.")


def _blood_echo_panel(ax, depth_mm, blood):
    """The blood echo frame after frame, with one crest followed as it moves."""
    frames = np.arange(len(blood))
    crests = [depth_mm[len(depth_mm) // 2]]
    for trace in blood:
        near = np.abs(depth_mm - crests[-1]) < 0.2
        crests.append(depth_mm[near][np.argmax(trace[near])])
    for k, trace in enumerate(blood):
        ax.plot(depth_mm, k - 0.45 * trace, color=COLORS["red"], lw=1.4)
    ax.plot(crests[1:], frames - 0.45, "o--", color=COLORS["ink"], lw=1, ms=4)
    ax.set(
        xlabel="depth (mm)",
        ylabel="frame",
        ylim=(len(blood) - 0.4, -0.7),
        yticks=frames,
        yticklabels=frames + 1,
    )
    titled(ax, "B   Mean removed: the blood", "Dots: one crest, frame after frame.")


def _kasai_panel(ax, iq, prf, echo_frequency, truth):
    """Kasai: the mean phase turn between frames is the echo's shift per frame."""
    frames = np.arange(len(iq))
    r1 = np.mean(np.conj(iq[:-1]) * iq[1:])
    mm_per_rad = 1e3 * C_SOUND / (4 * np.pi * echo_frequency)
    shift = -mm_per_rad * np.unwrap(np.angle(iq) - np.angle(iq[0]))
    fitted = -mm_per_rad * np.angle(r1) * frames
    time_ms = 1e3 * frames / prf
    velocity = -C_SOUND * prf / (4 * np.pi * echo_frequency) * np.angle(r1)
    ax.plot(time_ms, 1e3 * shift, "o", color=COLORS["red"], ms=7)
    ax.plot(time_ms, 1e3 * fitted, "--", color=COLORS["ink"])
    ax.plot(time_ms, truth * time_ms * 1e3, ":", color=COLORS["muted"])
    ax.text(
        0.04,
        0.95,
        f"slope = {velocity:.2f} m/s" + chr(10) + f"true    {truth:.2f} m/s",
        transform=ax.transAxes,
        va="top",
        family="monospace",
        fontsize=10,
    )
    ax.set(xlabel="time (ms)", ylabel="shift along the beam (um)")
    titled(
        ax,
        "C   Shift over time = speed",
        "Dots: each frame. Dashed: Kasai. Dotted: true.",
    )


def step3_velocity_figure(depth_mm, rf, iq, prf, echo_frequency, truth):
    """One voxel's echo to one velocity. `rf` (frames, depth): echo on a depth line through
    the voxel; `iq` (frames,): its clutter-filtered IQ; `truth`: true projected speed (m/s)."""
    fig, axs = plt.subplots(
        1, 3, figsize=(13, 4.6), layout="constrained", width_ratios=[1, 1, 1.1]
    )
    rf = rf / np.abs(rf).max()
    blood = rf - rf.mean(axis=0)
    blood /= np.abs(blood).max()
    _raw_echo_panel(axs[0], depth_mm, rf)
    _blood_echo_panel(axs[1], depth_mm, blood)
    _kasai_panel(axs[2], iq, prf, echo_frequency, truth)
    return fig


# %% Step 4: the receive groups, their projections, the fitted vectors.
def _projection_sketch_panel(ax, positions, petal_masks, source, palette):
    """Side view (x, depth) of how one voxel gets several projections of one velocity."""
    point = VESSEL_CENTER_MM[[0, 2]]
    ax.grid(False)
    ax.plot(positions[:, 0], 0 * positions[:, 0], "|", color=COLORS["faint"], ms=8)
    a_tx = unit(point - source[[0, 2]])
    velocity = 32 * unit(FLOW_DIRECTION[[0, 2]])
    ax.annotate(
        "",
        point + velocity,
        point,
        arrowprops={"arrowstyle": "-|>", "lw": 2.5, "color": COLORS["red"]},
    )
    ax.text(*(point + velocity + [1, 2]), "$v$", color=COLORS["red"], fontsize=15)
    ax.plot(*source[[0, 2]], "*", ms=16, color=COLORS["red"])
    ax.text(source[0] + 2, -3, "TX", color=COLORS["red"])
    ax.plot(*np.transpose([source[[0, 2]], point]), ls=":", color=COLORS["red"], lw=1)
    for k, label in zip((0, 1, 3), ("1", "2", "4")):  # groups in this plane
        receiver = positions[petal_masks[k]].mean(axis=0)[[0, 2]]
        ax.plot(*receiver, "o", ms=11, color=palette[k])
        ax.plot(*np.transpose([receiver, point]), ls=":", color=palette[k], lw=1)
        axis = -unit(a_tx + unit(point - receiver))  # d_k, drawn toward the probe
        ax.annotate(
            "",
            point + 16 * axis,
            point,
            arrowprops={"arrowstyle": "-|>", "lw": 1.6, "color": palette[k]},
        )
        ax.text(
            *(point + 19 * axis),
            f"$d_{label}$",
            color=palette[k],
            fontsize=13,
            ha="center",
        )
        foot = point + np.dot(velocity, axis) * axis
        ax.plot(*np.transpose([point, foot]), color=palette[k], lw=2.6)
        ax.plot(
            *np.transpose([point + velocity, foot]), ls="--", lw=0.8, color=palette[k]
        )
        side = 5 * np.array([axis[1], -axis[0]]) * (1 if k == 1 else -1)
        ax.text(
            *(foot + side), f"$m_{label}$", color=palette[k], fontsize=12, ha="center"
        )
    ax.text(
        0.98,
        0.04,
        r"$[d_1; \dots; d_5]\, v = [m_1; \dots; m_5]$",
        transform=ax.transAxes,
        ha="right",
        fontsize=12,
    )
    ax.set(
        xlabel="x (mm)",
        ylabel="depth z (mm)",
        xlim=(-50, 50),
        ylim=(84, -6),
        aspect="equal",
    )
    titled(
        ax,
        "B   One voxel, several projections",
        "d_k halves the angle between the TX ray and the ray to group k.",
    )


def _receive_groups_panel(ax, positions, petal_masks, palette):
    probe_axes(
        ax,
        positions,
        "A   Five receive groups",
        "The centre and four outer petals.",
    )
    for k, mask in enumerate(petal_masks):
        ax.scatter(*positions[mask, :2].T, s=22, color=palette[k])
        ax.text(
            *positions[mask, :2].mean(axis=0),
            str(k + 1),
            fontsize=16,
            fontweight="bold",
            ha="center",
            va="center",
            color="white",
            bbox={"boxstyle": "circle", "fc": palette[k], "ec": "none"},
        )


def _projection_maps_panel(fig, grid, maps, axes, palette):
    """Six small maps on the vessel cut: the projected speed each group measures."""
    s, t, _ = vessel_cut(float(np.diff(axes["z_mm"][:2])[0]))
    for k, (ax, (name, image)) in enumerate(zip(grid, maps.items())):
        ax.grid(False)
        shown = ax.imshow(
            image.T,
            extent=[s[0], s[-1], t[-1], t[0]],
            cmap="RdBu_r",
            vmin=-0.35,
            vmax=0.35,
        )
        ax.set_title(
            f"{k}   {name}" if k else name,
            fontsize=9.5,
            color=([COLORS["ink"]] + palette)[k],
        )
        ax.tick_params(labelbottom=k in (2, 5), labelleft=k < 3)
    titled(grid[0], "C   The speed each group measures", list(maps)[0])
    for ax in (grid[2], grid[5]):
        ax.set_xlabel("along the vessel (mm)")
    fig.colorbar(shown, ax=grid, label="projected speed (m/s)", shrink=0.7)


def step4_figure(
    positions, petal_masks, source, maps, velocity, flow_power, residual, axes
):
    """A: receive groups. B: projections of one voxel. C: each group's map. D: the fit."""
    palette = [COLORS[k] for k in ("ink", "blue", "orange", "aqua", "violet")]
    fig, panels = plt.subplot_mosaic(
        [["A", "B"], ["m0", "m3"], ["m1", "m4"], ["m2", "m5"], ["D", "D"]],
        figsize=(12, 15),
        layout="constrained",
        height_ratios=[4.6, 1.8, 1.8, 1.8, 4.0],
    )
    fig.get_layout_engine().set(h_pad=0.06, w_pad=0.06)
    _receive_groups_panel(panels["A"], positions, petal_masks, palette)
    _projection_sketch_panel(panels["B"], positions, petal_masks, source, palette)
    grid = [panels[f"m{k}"] for k in range(6)]
    _projection_maps_panel(fig, grid, maps, axes, palette)
    arrows = flow_cut(panels["D"], velocity, flow_power, residual, axes)
    fig.colorbar(arrows, ax=panels["D"], label="measured speed (m/s)", shrink=0.9)
    titled(
        panels["D"],
        "D   The five projections fitted into one vector per voxel",
        "Colour: measured. White: true. Yellow: vessel wall.",
    )
    return fig


# %% Step 5: the seven designs, their maps and their numbers.
def step5_figure(designs, axes):
    """One flow cut per design with its three headline numbers, and a reading guide."""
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
    """Every number behind the ranking, one row per design: error per component,
    direction error, error per third of the tube, and detection."""
    titles = list(scores)
    values = list(scores.values())
    rows = np.arange(len(values))
    fig, axs = plt.subplots(
        1,
        4,
        figsize=(14, 5.6),
        layout="constrained",
        sharey=True,
        width_ratios=[2.2, 1, 1, 1],
    )
    for ax in axs:  # zebra rows, one per design
        for row in rows[1::2]:
            ax.axhspan(row - 0.5, row + 0.5, color=COLORS["grid"], alpha=0.6, lw=0)
        ax.grid(axis="y", visible=False)
    # A: mean +- SD error of each velocity component.
    components = zip(
        ("vx", "vy", "vz (depth)"), ("blue", "orange", "aqua"), (-0.25, 0, 0.25)
    )
    for k, (label, color, shift) in enumerate(components):
        axs[0].errorbar(
            [v["bias xyz"][k] for v in values],
            rows + shift,
            xerr=[v["random xyz"][k] for v in values],
            fmt="o",
            ms=5,
            capsize=3,
            color=COLORS[color],
            label=label,
        )
    axs[0].axvline(0, color=COLORS["ink"], lw=0.9)
    axs[0].set(xlabel="velocity error: mean +- SD (% of peak speed)")
    axs[0].legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=3, fontsize=8.5
    )
    axs[0].set(
        yticks=rows,
        yticklabels=[t.replace(": ", chr(10)) for t in titles],
        ylim=(len(rows) - 0.5, -0.5),
    )
    titled(axs[0], "A   Each component", "Closer to 0 and shorter is better.")

    # B: angle between measured and true velocity.
    mean, spread = np.transpose([v["direction"] for v in values])
    axs[1].barh(rows, mean, 0.55, color="#9aa4b2")
    axs[1].errorbar(
        mean, rows, xerr=spread, fmt="none", color=COLORS["muted"], capsize=3
    )
    axs[1].set(xlabel="direction error (deg)", xlim=(0, None))
    titled(axs[1], "B   Direction", "Mean +- SD.")

    # C: systematic error in each third of the tube.
    thirds = zip(
        ("shallow", "middle", "deep"), ("violet", "yellow", "ink"), (-0.25, 0, 0.25)
    )
    for k, (third, color, shift) in enumerate(thirds):
        axs[2].barh(
            rows + shift,
            [v["systematic thirds"][k] for v in values],
            0.24,
            color=COLORS[color],
            label=third,
        )
    axs[2].set(xlabel="systematic error (%)")
    axs[2].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncols=3,
        fontsize=8.5,
        handlelength=1,
        columnspacing=0.8,
    )
    titled(axs[2], "C   Along the tube", "Each third on its own.")

    # D: precision and recall of the shown arrows.
    for key, color, shift in (("precision", "blue", -0.15), ("recall", "aqua", 0.15)):
        axs[3].barh(
            rows + shift, [v[key] for v in values], 0.3, color=COLORS[color], label=key
        )
    axs[3].set(xlabel="%", xlim=(0, 100))
    titled(axs[3], "D   Detection", "Blue: precision. Green: recall.")
    fig.suptitle(
        "The numbers behind the seven designs (with receiver noise)", **SUPTITLE
    )
    return fig


def _design_sketch(ax, positions, d):
    """TX caps (stars), RX groups (shaded), compounding mode, and the sign matrix."""
    probe_axes(ax, positions, d["title"], d["caption"])
    ax.set(xlabel="", ylabel="")
    ax.add_patch(
        plt.Circle(
            (0, 0), APERTURE_RADIUS_MM / 2, color=COLORS["ink"], alpha=0.07, lw=0
        )
    )
    for k in range(d["rx_petals"]):
        centre = 360 * k / d["rx_petals"]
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
        s=300,
        marker="*",
        color=COLORS["red"],
        edgecolor="white",
        zorder=3,
    )
    ax.text(
        0.02,
        0.02,
        "COMPOUNDED  +" if d["compound_tx"] else "APART  x",
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        color=COLORS["blue"] if d["compound_tx"] else COLORS["orange"],
    )
    inset = ax.inset_axes([0.74, 0.72, 0.26, 0.26])
    n = len(d["caps"])
    signs = hadamard(n) if d["coded"] else np.eye(n)
    inset.imshow(signs, cmap="bwr", vmin=-1, vmax=1)
    inset.set(xticks=[], yticks=[], xlabel="cap", ylabel="emission")
    inset.set_title("+-1 signs" if d["coded"] else "one cap each", fontsize=8.5)


def step5_designs_figure(positions, designs):
    """One sketch per design: which caps fire (TX), how their images are combined,
    which groups listen (RX), and the emission x cap sign matrix of one frame."""
    fig, axs = plt.subplots(2, 4, figsize=(20, 12.5), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.25)
    for ax, d in zip(axs.flat, designs):
        _design_sketch(ax, positions, d)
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
        "COMPOUNDED +: the cap images are added coherently into\n"
        "one image before the receive groups (lower floor,\n"
        "fewer projections).\n"
        "APART x: each cap image is its own projection.\n\n"
        "Direction of a projection: mean path = (a_tx + a_rx)/2\n"
        "from the geometry; k shift = the phase step between\n"
        "neighbouring voxels, measured in the image.",
        va="top",
        fontsize=10.5,
        color=COLORS["muted"],
    )
    fig.suptitle(
        "The seven designs: what fires, what listens, how it is combined", **SUPTITLE
    )
    return fig


# %% Step 6: the ranking and the best design in 3-D.
def step6_figure(scores, control, image_3d):
    """A: errors per design (+ the design 7 control). B: detection. C: design 7 in 3-D."""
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
