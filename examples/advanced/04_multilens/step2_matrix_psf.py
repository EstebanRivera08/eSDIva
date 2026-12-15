"""
Step 2: depth-resolved 3-D point PSF of the diverging-multilens matrix (Fig. 2).

The paper of Haidour et al. (Nat. Commun. 2025, s41467-025-64911-z) tiles 252 of
the diverging caps of step1_element_fit.py on an 18x14 grid at 5.48 mm pitch, 1 MHz, and characterises
its PSF versus depth (their Fig. 2). The sequence is synthetic-aperture: the 16 elements of
the central 4x4 block each fire one diverging wave, every element receives with uniform unit
apodization (fixed full aperture, no F-number), and the 16 echoes are compounded on receive.

The decisive detail is where each cap sits for the beamformer. A rigid diverging cap
radiates from its centre of curvature — the virtual source, here ~-1.8 mm behind the aperture
— not the z = 0 plane. `virtual_source_m` returns it from the cap geometry alone (no field
simulated). Beamforming from z = 0 instead mis-times every echo by the cap's curvature and
defocuses the compound. Both TX source and RX element are referenced to that depth, and the
constant `2|z_vs|/c` round-trip pedestal it adds is removed with `t_offset_s`. A sweep over
{z = 0, rim, virtual source} prints the main-lobe width — the field proof that the geometric
datum is the right one.

Phantom (paper): three points at 30, 45, 60 mm depth in a 104 x 70 x 100 mm box. The 5.48 mm
pitch is 3.6 lambda, far above lambda/2, so the grating lobes are real, not an artefact.

252 caps x 16 transmits is heavy — lower `NO_SUB` or coarsen the grid if too slow.

Run with:
    uv run examples/advanced/04_multilens/step2_matrix_psf.py
"""

# %% Setup.
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import os

import pyvista as pv

sys.path.insert(0, str(Path(__file__).parents[1]))  # advanced/, for config.py.
from config import SAVE_FIG, fig_folder
from step1_element_fit import optimized_aspheric

from esdiva.beamforming import RF2IQ, das_volume
from esdiva.reception import Reception
from esdiva.transducers import CustomTransducer

FIG_FOLDER = fig_folder(__file__)  # expected/ or out/ next to this script.

C0, FC, FS = 1540.0, 1e6, 50e6
N_X, N_Y, PITCH_MM = 18, 14, 5.48  # paper's 18x14 matrix on a 5.48 mm grid
N_SOURCES = 16  # the central 4x4 block, one diverging transmit each
DEPTHS_MM = [30.0, 45.0, 60.0]  # paper's three scatterer depths
# Laptop (default) or desktop: ESDIVA_MACHINE=desktop for the full-resolution run.
MACHINE = os.environ.get("ESDIVA_MACHINE", "laptop")
# Patches per cap diameter: 10 under-resolves the cap beam (-6 dB at 28 instead of 33 deg).
NO_SUB = 20 if MACHINE == "desktop" else 12
VOXEL_MM = 0.5  # 3-D render voxel: a coarser one misses the ~1.5 mm main lobe (peak -6 dB)
DB_FLOOR = -30.0  # display floor of the 2D map panels (grating lobes sit near -22 dB)

# %% Tile 252 copies of the step 1 cap (the free-aspheric fit) on the paper's grid.
element = optimized_aspheric(no_sub_diameter=NO_SUB)
xs = (np.arange(N_X) - (N_X - 1) / 2) * PITCH_MM
ys = (np.arange(N_Y) - (N_Y - 1) / 2) * PITCH_MM
gx, gy = np.meshgrid(xs, ys)
positions_mm = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
n_el = positions_mm.shape[0]
print(
    f"Matrix: {n_el} elements ({N_X}x{N_Y}), aperture "
    f"{N_X * PITCH_MM:.0f} x {N_Y * PITCH_MM:.0f} mm, {FC / 1e6:.0f} MHz"
)

# Cap virtual source (mm, signed; <0 = behind the aperture) — the beamforming datum.
# Keep the rim depth too, for the datum sweep below.
Z_VS_MM = float(element.virtual_source_m[2]) * 1e3
rim_mm = float(
    np.array(element.sub_quad_verts).mean(axis=1)[:, 2].min() * 1e3
)  # deepest patch centre
print(f"Lens virtual source z = {Z_VS_MM:.2f} mm (rim at {rim_mm:.2f} mm)")

# %% Transmit and receive probes, with their impulse responses.
# Separate TX and RX objects: each event drives one transmit element while every element
# records; a shared object would apply that one-element apodization on receive too.
tx = CustomTransducer([element] * n_el, positions_mm, frequency_Hz=FC)
rx = CustomTransducer([element] * n_el, positions_mm, frequency_Hz=FC)

# TX/RX impulse responses: a 2-cycle 1 MHz burst (bare drive — the band-limited pulse
# carries the pulse-echo shaping). Skipping them widens the PSF and raises sidelobes.
t_ir = np.arange(0, 2 / FC, 1 / FS)
burst = (np.sin(2 * np.pi * FC * t_ir) * np.hanning(len(t_ir))).astype(np.float32)
tx.impulse_response = burst
rx.impulse_response = burst
tx.excitation = burst

# The 16 axis-nearest elements are the middle 4x4 block: its far corner is 2.12 pitches out,
# the next element 2.55, so the nearest-16 cannot leak outside the block.
central = np.argsort(np.hypot(positions_mm[:, 0], positions_mm[:, 1]))[:N_SOURCES]


def envelope(volume, axes):
    """|RF2IQ| along depth (z = axis 2) of a beamformed RF volume (Learn 06, 09)."""
    z_m = axes["z_mm"] * 1e-3
    fs_depth = C0 / (2 * (z_m[1] - z_m[0]))  # One depth step = a round trip of 2·dz/c.
    return np.abs(RF2IQ(volume, fs_depth, FC, t0=2 * z_m[0] / C0, axis=2))


def make_events(datum_z_mm):
    """16 one-hot diverging transmits, each beamformed from `datum_z_mm` behind the element.

    `virtual_source_mm` sets the transmit wave origin (read only by DAS); `delays`/
    `apodization` drive the simulation, one element at a time."""
    events = []
    for e in central:
        apod = np.zeros(n_el, dtype=np.float32)
        apod[e] = 1.0
        events.append(
            {
                "delays": np.zeros(n_el, dtype=np.float32),
                "apodization": apod,
                "virtual_source_mm": [
                    positions_mm[e, 0],
                    positions_mm[e, 1],
                    datum_z_mm,
                ],
            }
        )
    return events


def receive_probe_at(datum_z_mm):
    """The probe as the beamformer hears it: every cap moved to depth `datum_z_mm`
    (e.g. its virtual source). The simulated `tx`/`rx` keep their real geometry."""
    shift = np.eye(4)
    shift[2, 3] = datum_z_mm
    probe = CustomTransducer([element] * n_el, positions_mm, frequency_Hz=FC)
    probe.transform(shift)
    return probe


def datum_offset_s(datum_z_mm):
    """Remove the constant round-trip pedestal of a datum behind the surface.

    A datum at `z_vs < 0` lengthens every path by |z_vs| per leg vs the z=0 RF reference —
    a 2|z_vs|/c pedestal, equal for all elements. Subtracting it restores the true depth
    while keeping the (correct) cap curvature in the lateral focusing."""
    return -2.0 * abs(datum_z_mm) * 1e-3 / C0


# Receive on the whole probe, uniform weights (the paper's sequence). F-number 0.2 opens
# the aperture to 75 mm half-width at 30 mm, past the array corner: every cap listens.
RX_APOD, FNUM = "rect", 0.2

# Three unit point targets at the paper's depths, on the axis.
scat_mm = np.array([[0.0, 0.0, z] for z in DEPTHS_MM], dtype=np.float32)
scat_amp = np.ones(len(DEPTHS_MM), dtype=np.float32)

# %% Simulate the 16 diverging transmits once (Learn 05, synthetic aperture as Learn 13).
# The RF does not depend on the beamforming datum, so it is re-beamformed for each one.
sim = Reception(tx, rx, fs=FS, c=C0, verbose=False)
rf, coords = sim.sequence_rf(scat_mm, scat_amp, make_events(Z_VS_MM))


def fwhm_6db(axis_mm, line_db):
    """-6 dB width (mm) of a PSF cut, by linear interpolation around the peak."""
    peak = int(np.argmax(line_db))
    below = line_db <= -6.0
    left = np.where(below[:peak])[0]
    right = np.where(below[peak:])[0]
    if not left.size or not right.size:
        return float("nan")

    def cross(i, j):  # linear interp of the -6 dB level between samples i and j
        f = (-6.0 - line_db[i]) / (line_db[j] - line_db[i])
        return axis_mm[i] + f * (axis_mm[j] - axis_mm[i])

    il = left[-1]  # last sample below -6 dB left of the peak
    ir = peak + right[0]  # first sample below -6 dB right of the peak
    return float(cross(ir, ir - 1) - cross(il, il + 1))


def fine_plane(depth_mm, datum_z_mm):
    """Envelope dB of a fine 0.1 mm xz plane through one target → (x_mm, z_mm, image Nx,Nz).

    The ~1 mm lobe is far below the render grid, so widths are read here, not off the render."""
    fine = {
        "x_extent": [-50, 50],
        "y_extent": [0.0, 0.1],
        "z_extent": [depth_mm - 8, depth_mm + 8],
        "dx": 0.1,
        "dy": 0.1,
        "dz": 0.1,
    }
    fvol, fax = das_volume(
        rf,
        coords,
        make_events(datum_z_mm),
        receive_probe_at(datum_z_mm),
        fine,
        c=C0,
        fnum=FNUM,
        rx_apodization=RX_APOD,
        t_offset_s=datum_offset_s(datum_z_mm),
    )
    fenv = envelope(fvol, fax)
    # Clip at -60 dB (below the -50 dB profile axis) so the full grating ladder resolves.
    fdb = 20 * np.log10(np.clip(fenv / fenv.max(), 10 ** (-60.0 / 20), None))
    return fax["x_mm"], fax["z_mm"], fdb[:, 0, :]


# %% Where does a lens cap sit for the beamformer? Three choices.
# Lateral -6 dB width per depth with the datum at z = 0, at the rim, at the virtual source.
print("\nLateral -6 dB width (mm) vs beamforming datum:")
print(f"  {'depth':>6} | {'z=0':>7} | {'rim':>7} | {'virt.src':>8}")
for z in DEPTHS_MM:
    widths = []
    for datum in (0.0, rim_mm, Z_VS_MM):
        xf, zf, fdb = fine_plane(z, datum)
        jz = int(np.argmin(np.abs(zf - z)))
        widths.append(fwhm_6db(xf, fdb[:, jz]))
    print(f"  {z:>5.0f} | {widths[0]:>7.2f} | {widths[1]:>7.2f} | {widths[2]:>8.2f}")

# %% The point spread with the virtual-source reference (PSF, Learn 07).
lat_lines, axi_lines, metrics = {}, {}, {}
for z in DEPTHS_MM:
    xf, zf, fdb = fine_plane(z, Z_VS_MM)
    jz = int(np.argmin(np.abs(zf - z)))
    ix = int(np.argmin(np.abs(xf - 0.0)))
    lat_db, axi_db = fdb[:, jz], fdb[ix, :]
    lat_lines[z], axi_lines[z] = (xf, lat_db), (zf, axi_db)
    gl = float(lat_db[np.abs(xf) > 3.0].max())  # peak grating/side lobe
    metrics[z] = (fwhm_6db(xf, lat_db), fwhm_6db(zf, axi_db), gl)
print("\nVirtual-source datum, per depth:")
for z in DEPTHS_MM:
    lat, axi, gl = metrics[z]
    print(
        f"  z={z:>4.0f} mm: lateral {lat:.2f} mm, axial {axi:.2f} mm, lobe {gl:.1f} dB"
    )
print("  (paper: 1.06 mm lateral, grating lobes -22.4 dB)")

# %% Beamform the whole volume (Learn 09) and draw it (mapper="smart", Learn 12).
# The paper's 104 x 70 mm box; 0.5 mm puts 2-3 samples across the ~1 mm main lobe.
grid_mm = {
    "x_extent": [-52, 52],
    "y_extent": [-35, 35],
    "z_extent": [20, 70],
    "dx": VOXEL_MM,
    "dy": 2 * VOXEL_MM,  # elevation kept coarse: the spots sit at y~0
    "dz": 0.25,  # RF2IQ along depth needs c/(2·dz) > 3·fc (Learn 06, 09)
}
vol, axes = das_volume(
    rf,
    coords,
    make_events(Z_VS_MM),
    receive_probe_at(Z_VS_MM),
    grid_mm,
    c=C0,
    fnum=FNUM,
    rx_apodization=RX_APOD,
    t_offset_s=datum_offset_s(Z_VS_MM),
)
env = envelope(vol, axes)
db = 20 * np.log10(np.clip(env / env.max(), 10 ** (DB_FLOOR / 20), None))
x_mm, y_mm, z_mm = axes["x_mm"], axes["y_mm"], axes["z_mm"]
iy0 = int(np.argmin(np.abs(y_mm - 0.0)))
iz_mid = int(np.argmin(np.abs(z_mm - DEPTHS_MM[1])))

# Fig. 2-style render: grey dB, linear opacity over 30 dB, depth pointing down.
RENDER_FLOOR = -30.0  # display window for the volume render

img = pv.ImageData(
    dimensions=db.shape,
    spacing=(grid_mm["dx"], grid_mm["dy"], grid_mm["dz"]),
    origin=(float(x_mm[0]), float(y_mm[0]), float(z_mm[0])),
)
img["dB"] = db.flatten(order="F")  # ImageData point data is x-fastest (Fortran order)


def render_psf(with_probe):
    """Build the PSF volume plotter; with_probe overlays the 252-cap probe mesh at z=0.

    The probe is coloured by apodization (cmap "cool") and self-lit (ambient=1) so it reads
    cleanly on black rather than being shaded dark."""
    pl = pv.Plotter(off_screen=SAVE_FIG, window_size=(900, 800))
    pl.set_background("black")
    pl.add_volume(
        img,
        scalars="dB",
        cmap="gray",
        opacity="linear",
        clim=[RENDER_FLOOR, 0.0],
        mapper="smart",
        scalar_bar_args={
            "title": "dB",
            "color": "white",
        },  # colorbar text white on black
    )
    pl.add_mesh(img.outline(), color="white", line_width=2)
    if with_probe:
        pl.add_mesh(
            tx.get_mesh(),
            scalars="Apodization",
            cmap="cool",
            clim=(0.0, 1.0),  # fixed 0..1 so uniform apod=1 maps to the cmap's pink end
            ambient=1.0,
            show_scalar_bar=False,
        )
    pl.show_grid(
        xtitle="x (mm)", ytitle="y (mm)", ztitle="z (mm)", color="white", n_zlabels=4
    )
    pl.add_axes(
        xlabel="x (mm)", ylabel="y (mm)", zlabel="z (mm)", color="white"
    )  # label text white on black
    pl.camera_position = "yz"
    pl.camera.azimuth = 35
    pl.camera.elevation = 20
    pl.camera.up = (0.0, 0.0, -1.0)  # z points down (depth), probe at top
    pl.reset_camera()  # refit so the z=0 probe (above the box) stays in frame
    return pl


# Quantitative view: the xz slice through the three targets, the lateral PSF profiles at
# each depth (with the -6 dB resolution), and the xy grating-lobe star at the mid target.
fig, ax = plt.subplots(1, 3, figsize=(16, 5))
ax[0].pcolormesh(
    x_mm, z_mm, db[:, iy0, :].T, cmap="gray", shading="gouraud", vmin=DB_FLOOR, vmax=0
)
ax[0].set(xlabel="x (mm)", ylabel="z (mm)", title="xz slice (y = 0)")
ax[0].set_xlim(-25, 25)
ax[0].invert_yaxis()
ax[0].set_aspect("equal")
for z in DEPTHS_MM:
    xf, lat_db = lat_lines[z]
    lat = metrics[z][0]
    ax[1].plot(xf, lat_db, label=f"z={z:.0f} mm ({lat:.2f} mm)")
ax[1].axhline(-6.0, color="0.6", ls="--", lw=1)
ax[1].set(
    xlabel="x (mm)",
    ylabel="dB",
    title="lateral PSF vs depth",
    xlim=(-50, 50),
    ylim=(-50, 0),
)
ax[1].legend(loc="upper right")
m1 = ax[2].pcolormesh(
    x_mm,
    y_mm,
    db[:, :, iz_mid].T,
    cmap="gray",
    shading="gouraud",
    vmin=DB_FLOOR,
    vmax=0,
)
ax[2].set(
    xlabel="x (mm)", ylabel="y (mm)", title=f"xy slice at z = {DEPTHS_MM[1]:.0f} mm"
)
ax[2].set_aspect("equal")
fig.colorbar(m1, ax=ax[2], label="dB")
fig.tight_layout()

if SAVE_FIG:
    FIG_FOLDER.mkdir(exist_ok=True)
    for name, with_probe in (
        ("step2_matrix_psf", False),
        ("step2_matrix_psf_probe", True),
    ):
        pl = render_psf(with_probe)
        render_path = str(FIG_FOLDER / f"{name}.png")
        pl.screenshot(render_path)
        pl.close()
    slices_path = str(FIG_FOLDER / "step2_matrix_psf_slices.png")
    fig.savefig(slices_path, dpi=130)
else:
    render_psf(True).show()
    render_psf(False).show()
    plt.show()

# %% [markdown]
# **Where next.** Study 05 puts the same caps on a sparse spiral and measures the full
# 3-D velocity vector of the blood.
