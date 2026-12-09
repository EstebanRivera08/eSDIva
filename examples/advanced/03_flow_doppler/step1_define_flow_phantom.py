"""
Step 1 — define the Bercoff compound-Doppler experiment.

Reproduces the central comparison of ultrafast compound Doppler (Bercoff et al.,
IEEE TUFFC 58(1):134-147, 2011): a colour-flow image from a few TILTED PLANE
WAVES, coherently summed, matches conventional line-by-line focused Doppler for
far fewer emissions — 8x fewer here. Everything steps 2-4 need is declared HERE;
run it directly to preview the setup in 3-D.

THE CLAIM. Conventional Doppler scans one focused line at a time, each line
needing its own ensemble ("packet") of E emissions → cost `N_lines·E`. Ultrafast
compounding insonifies the whole box every emission → one ensemble images
everything, cost `N_angles·E`. The saving is `N_lines/N_angles` (10-15x for a
~100-line box at ~9 angles). Three acquisitions on ONE phantom, same Doppler PRF,
estimator and velocity scale:

    A  conventional   N_LINES x E_SHORT   focused transmits (the reference)
    B  ultrafast      N_ANGLES x E_SHORT  compounded plane waves (the speed claim)
    C  sensitivity    N_ANGLES x E_LONG   A's emission budget on a longer ensemble

A vs B tests "same performance, fewer emissions"; C tests the paper's other
option — keep the time, buy sensitivity instead of speed.

THE DESIGN RULE. `N_angles = PRF_max / PRF_doppler`, where `PRF_max = c/(2·z_max)`
is the depth limit (cannot fire until the last echo is back) and `PRF_doppler`
is the slow-time rate the velocity scale needs. At `z_max = 22.5 mm`,
`PRF_max = 34.2 kHz`, so 9 angles cap the Doppler PRF at 3.7 kHz. Compounding is
paid for in velocity range.

THE PROBE. 3 MHz linear array, 64 elements on half-λ pitch, 14 mm elevation
aperture with a lens focused on the vessel. Elevation is the axis the image
cannot show and where Doppler quietly goes wrong — a voxel averages out-of-plane
blood that is slower, flattening the profile. The lens pins the elevation slice
to 0.61 mm against a 4 mm lumen, so the colour map reports flow, not beam. Note
`elevation_focus_mm` is the lens RADIUS OF CURVATURE, not the focal depth (rim =
z=0 datum → line focus one sagitta = 1.46 mm shallower); the probe is asked
(`elevation_focus_depth_mm`), not assumed.

SIZING. The bill is (scatterers·emissions) and is wavelength-invariant — line
spacing, resolution cell and speckle density all scale with λ together. So
counts are set from the MEASURED cell `CELL_MM3` (5 blood scatterers/cell, 1.2
tissue), not picked by eye; under-sample and the flow map turns moth-eaten. 72
lines, not a clinical ~100: both bill terms grow with box width, so this box
shows 8.0x where a 100-line one shows 10-15x — same mechanism, shorter lever.

WHAT DOPPLER MEASURES. Not a shift inside one echo — the PHASE an echo gains
emission to emission as blood moves `v/PRF` between them (receding `dz` → round
trip `+2·dz` → phase `+4π·f·dz/c`). `sequence_rf` reproduces that with one cloud
PER EMISSION `(N_events, N_scat, 3)`; eSDIva has no slow-time clock, so the
trajectory is ours — `pos = pos0 + v·(m/PRF)` in `blood_at()`. Scatterers are
frozen WITHIN an emission (the Field II modelling boundary), so the RF carries
the inter-emission phase, not an intra-pulse shift. Only the AXIAL component is
visible, hence the vessel is tilted `THETA_DEG` and the truth is `V_PEAK·cos θ`.

Run with:
    uv run examples/advanced/03_flow_doppler/step1_define_flow_phantom.py
(previews the phantom; normally imported by steps 2-4).
"""

# %% Setup.
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))  # advanced/, for config.py.
from config import SAVE_FIG, fig_folder  # noqa: E402

from doppler_tools import echo_center_frequency, iq2doppler, rf2iq, wfilt  # noqa: E402

from esdiva.beamforming import das_volume  # noqa: E402
from esdiva.reception import Reception  # noqa: E402
from esdiva.transducers import LinearArrayTransducer  # noqa: E402

FIG_FOLDER = fig_folder(__file__)  # expected/ or out/ next to this script.

# %% Medium, probe and pulse.
C = 1540.0  # m/s
FS = 30e6  # Hz — RF sampling, 10 per carrier cycle
FC = 3e6  # Hz — probe centre frequency (NOMINAL; measured in step 3)
PULSE_CYCLES = 2
LAMBDA_MM = C / FC * 1e3  # 0.513 mm

# 64 elements on a half-wavelength pitch: no grating lobes at any steering angle.
N_ELEMENTS = 64
ELEMENT_WIDTH_MM = 0.220
KERF_MM = 0.020
PITCH_MM = ELEMENT_WIDTH_MM + KERF_MM  # 0.240 mm = 0.47 lambda
APERTURE_MM = N_ELEMENTS * PITCH_MM  # 15.36 mm

# Elevation lens focused on the vessel, so out-of-plane (slower) blood stays out.
# ELEVATION_FOCUS_MM is the lens RADIUS; the focus is one sagitta (1.46 mm) shallower:
# radius = sqrt(z_focus^2 + (H/2)^2) puts it on the vessel.
ELEMENT_HEIGHT_MM = 14.0
ELEVATION_FOCUS_MM = 17.464  # -> line focus at 16.000 mm
NO_SUB_Y = 6  # patches across the curved lens; 6 matches 10 to 0.04 mm

# %% The colour box and the two sequences.
BOX_X_MM = 9.225  # half-width of the imaged colour box
BOX_Z_MM = (10.5, 21.5)
Z_MAX_MM = 22.5  # deepest scatterer — this sets PRF_max

# One focused line every ~lambda / 2, as a scanner does. 72 lines (clinical: ~100),
# so the speed-up is 8x here instead of 10-15x.
N_LINES = 72
DX_MM = 2 * BOX_X_MM / N_LINES  # 0.256 mm, about lambda/2
Z_FOCUS_MM = 16.0  # transmit focus, at the vessel depth

# 9 tilted plane waves, the number reported to match conventional resolution.
# Wider tilts sharpen the compound focus up to the aperture half-angle (25.6 deg),
# then stop helping (measured PSF: +/-10 deg 1.70 mm, +/-20 1.20, +/-26 1.20).
N_ANGLES = 9
ANGLES_DEG = np.linspace(-20.0, 20.0, N_ANGLES)

E_SHORT = 8  # ensemble (packet) length of arms A and B
E_LONG = 32  # arm C: A's emission budget spent on a 4x longer ensemble

# One Doppler PRF for every arm, so all share one velocity scale.
# 3.7 kHz x 9 angles = 33.3 kHz of emissions, just inside the 34.2 kHz depth limit.
PRF_DOPPLER = 3700.0
PRF_MAX = C / (2.0 * Z_MAX_MM * 1e-3)  # depth limit on the emission rate
PRF_EMISSION = PRF_DOPPLER * N_ANGLES  # what arm B/C actually fire at

N_EMISSIONS_A = N_LINES * E_SHORT
N_EMISSIONS_B = N_ANGLES * E_SHORT
N_EMISSIONS_C = N_ANGLES * E_LONG
SPEEDUP = N_EMISSIONS_A / N_EMISSIONS_B

# %% The vessel.
THETA_DEG = 60.0  # tilt away from the beam axis
# Headroom under Nyquist: the spectral envelope overshoots the true peak by ~15 %.
V_PEAK = 0.45  # m/s on the vessel axis -> 22.5 cm/s axial, ~44 % of Nyquist
VESSEL_CENTER_MM = np.array([0.0, 0.0, 16.0])
# 4 mm lumen, sized against the weakest axis of the cell: 1.25 mm lateral.
VESSEL_RADIUS_MM = 2.0
VESSEL_LENGTH_MM = 24.0

# MEASURED resolution cell (-6 dB point-target widths); lambda F# under-predicts it 1.5x.
CELL_LAT_MM = 1.25  # 9-angle compound; a single focused transmit gives 0.70
CELL_ELEV_MM = 0.61  # matches lambda*z/H to 3 % - a FOCUSED elevation aperture
CELL_AX_MM = 0.32
CELL_MM3 = CELL_LAT_MM * CELL_ELEV_MM * CELL_AX_MM

# Scatterers per resolution cell: 5 for blood (fewer and the flow map turns patchy),
# 1.2 for tissue (a compromise with runtime).
N_TISSUE = 6000  # 1.2 per resolution cell
N_BLOOD = 6180  # 5.0 per resolution cell
# Blood echoes much weaker than tissue (real: -40 to -60 dB). -14 dB keeps the lumen
# dark while the flow still survives the short 8-emission ensemble.
BLOOD_ECHOGENICITY = 0.2
# Thicker than the vessel in y, so the lumen is not clipped out of plane.
BOX_MM = {"x": (-10.2, 10.2), "y": (-2.3, 2.3), "z": (9.5, Z_MAX_MM)}
SEED = 2026
# Tissue-only patch (x, z) where the wall filter's tissue suppression is measured;
# at z = 11 mm the lumen is near x = -8.7 mm, far from it.
CLUTTER_ROI_MM = (8.0, 11.0)

# %% Beamforming grid: one elevation slice, the plane a linear array resolves.
GRID_MM = {
    "x_extent": [-BOX_X_MM, BOX_X_MM],
    "y_extent": [-0.05, 0.05],
    "z_extent": [BOX_Z_MM[0], BOX_Z_MM[1]],
    "dx": DX_MM,  # one voxel column per conventional line
    "dy": 0.10,
    # Depth step samples the carrier, not just the envelope: c / (2 dz) = 7.7 MHz.
    "dz": 0.10,
}
GATE_MM = (0.0, 16.0)  # (x, z) of the spectral-Doppler sample volume

# Derived.
THETA = np.deg2rad(THETA_DEG)
FLOW_DIR = np.array([np.sin(THETA), 0.0, np.cos(THETA)])
V_AXIAL_TRUE = V_PEAK * np.cos(THETA)  # the number Doppler must recover
V_NYQUIST = C * PRF_DOPPLER / (4.0 * FC)  # nominal-frequency estimate

OUT_DIR = Path(__file__).parent / "out"
RF_DIRS = {arm: OUT_DIR / f"RF_{arm}" for arm in ("A", "B", "C")}
IQ_FILE = OUT_DIR / "doppler_results.npz"
METRICS_FILE = OUT_DIR / "metrics.json"

ARMS = {
    "A": {
        "label": "conventional focused",
        "n_emissions": N_EMISSIONS_A,
        "ensemble": E_SHORT,
    },
    "B": {
        "label": "ultrafast compound",
        "n_emissions": N_EMISSIONS_B,
        "ensemble": E_SHORT,
    },
    "C": {
        "label": "ultrafast, long ensemble",
        "n_emissions": N_EMISSIONS_C,
        "ensemble": E_LONG,
    },
}


# %% The probe, the three sequences and the moving phantom.
def make_probe():
    """One linear array. TX and RX must be SEPARATE instances.

    Reception applies delays and apodization PER RECEIVE CHANNEL, so passing one
    object as both would also stamp the transmit law onto the receive traces and
    silently corrupt the RF.
    """
    return LinearArrayTransducer(
        n_elements=N_ELEMENTS,
        element_width_mm=ELEMENT_WIDTH_MM,
        element_height_mm=ELEMENT_HEIGHT_MM,
        kerf_mm=KERF_MM,
        no_sub_x=1,
        no_sub_y=NO_SUB_Y,
        elevation_focus_mm=ELEVATION_FOCUS_MM,
        frequency_Hz=FC,
    )


def excitation():
    """The electrical drive: a 2-cycle Hanning-windowed burst at `FC`."""
    t = np.arange(0, PULSE_CYCLES / FC, 1.0 / FS)
    return (np.sin(2 * np.pi * FC * t) * np.hanning(len(t))).astype(np.float32)


def build_simulator():
    """Probe pair + `Reception`, with the piezo impulse responses SET.

    A physical probe band-passes the signal twice — drive x TX impulse response
    x RX impulse response. Omitting them models ideally broadband elements, and
    the aperture's own low-frequency diffraction tails then dominate the received
    spectrum. For a Doppler study that is not cosmetic: the velocity scale is
    inversely proportional to the echo's centre frequency (step 3), so a wrong
    spectrum is a wrong velocity.
    """
    tx, rx = make_probe(), make_probe()
    exc = excitation()
    tx.impulse_response = exc.copy()
    rx.impulse_response = exc.copy()
    sim = Reception(tx, rx, c=C, fs=FS, excitation=exc, verbose=False)
    return sim, tx, rx


def line_positions_mm():
    """Lateral centre of each conventional scan line.

    Deliberately the SAME lateral positions as the beamforming grid's voxel
    columns, so a conventional line and an ultrafast voxel column can be
    compared directly without resampling one onto the other.
    """
    return np.arange(-BOX_X_MM, BOX_X_MM, DX_MM)[:N_LINES]


def focused_events(probe, ensemble=E_SHORT):
    """Arm A: one focused transmit per line, each repeated `ensemble` times.

    A conventional colour-Doppler scanner dwells on a line for a whole PACKET of
    emissions before stepping to the next, because the velocity at that line is
    estimated from the slow-time phase within its own packet. The event order
    here is therefore line-major: all of line 0's ensemble, then line 1's.

    `virtual_source_mm` carries the transmit focus for `das_volume`, which needs
    the wavefront geometry; the simulator itself reads only delays/apodization.
    """
    events = []
    for x_line in line_positions_mm():
        focus = [float(x_line), 0.0, Z_FOCUS_MM]
        probe.compute_delays(focus_mm=focus)
        delays = np.asarray(probe.delays, np.float32).copy()
        for _ in range(ensemble):
            events.append(
                {
                    "delays": delays,
                    "apodization": np.ones(N_ELEMENTS, np.float32),
                    "virtual_source_mm": focus,
                }
            )
    probe.compute_delays(angle_steering_deg=0.0)  # leave the probe unsteered
    return events


def compound_events(probe, ensemble=E_SHORT):
    """Arms B and C: `N_ANGLES` tilted plane waves, re-fired every frame.

    The SAME angle list repeats for every compound frame. Keeping the transmit
    pattern identical frame to frame is what makes the slow-time phase a pure
    motion effect — a transmit that changed between frames would move the echoes
    by itself, and no estimator could separate that from flow.
    """
    frame = []
    for angle in ANGLES_DEG:
        probe.compute_delays(angle_steering_deg=float(angle))
        frame.append(
            {
                "delays": np.asarray(probe.delays, np.float32).copy(),
                "apodization": np.ones(N_ELEMENTS, np.float32),
                "angles_deg": float(angle),
            }
        )
    probe.compute_delays(angle_steering_deg=0.0)
    return frame * ensemble, frame


def build_phantom(n_emissions, prf_emission, profile="poiseuille"):
    """Stationary tissue speckle + a tilted vessel, one cloud per emission.

    Parameters
    ----------
    n_emissions : int
        Length of the sequence this phantom will feed.
    prf_emission : float
        Rate at which those emissions are fired (Hz). Blood advances `v/PRF`
        between consecutive emissions, so the sequences differ here: the
        compounded ones fire at `N_ANGLES x PRF_DOPPLER`, the conventional one
        sends a single beam per slow-time sample at `PRF_DOPPLER`.
    profile : {'poiseuille', 'plug'}, default 'poiseuille'
        Velocity profile across the lumen. ``'poiseuille'`` is the physical
        parabola; ``'plug'`` puts every scatterer at `V_PEAK` and exists as the
        control in `step5_error_budget.py`, where removing the velocity gradient is
        what separates PSF smoothing from an outright scale error.

    Returns
    -------
    positions_mm : (n_emissions, N_scat, 3) numpy.ndarray
        The moving phantom `sequence_rf` consumes. Tissue rows are identical in
        every frame; only the blood rows advance.
    amplitudes : (N_scat,) numpy.ndarray
        Fixed for the whole sequence.
    truth : dict
        Bookkeeping for steps 3 and 4.
    """
    rng = np.random.default_rng(SEED)

    # Vessel cross-section basis: e1 in the imaging plane, e2 along elevation.
    e1 = np.array([np.cos(THETA), 0.0, -np.sin(THETA)])
    e2 = np.array([0.0, 1.0, 0.0])
    s0 = rng.uniform(-VESSEL_LENGTH_MM / 2, VESSEL_LENGTH_MM / 2, N_BLOOD)
    # sqrt() of a uniform draw fills the disc evenly; radius alone would crowd
    # the axis and bias the velocity distribution toward the fast centre.
    radius = VESSEL_RADIUS_MM * np.sqrt(rng.uniform(0, 1, N_BLOOD))
    phi = rng.uniform(0, 2 * np.pi, N_BLOOD)
    offset = radius[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
    # Poiseuille: laminar flow in a tube is parabolic — fastest on the axis, zero
    # at the wall. This is what gives the Doppler spectrum its width.
    if profile == "poiseuille":
        v_blood = V_PEAK * (1.0 - (radius / VESSEL_RADIUS_MM) ** 2)
    elif profile == "plug":
        # Every scatterer at one velocity. Not physical for a tube, but it is
        # the control that removes the velocity GRADIENT while changing nothing
        # else, which is what isolates gradient smoothing from a scale error.
        v_blood = np.full(N_BLOOD, V_PEAK)
    else:
        raise ValueError(f"unknown profile {profile!r}; use 'poiseuille' or 'plug'.")
    amp_blood = (BLOOD_ECHOGENICITY * rng.standard_normal(N_BLOOD)).astype(np.float32)

    # Tissue everywhere except inside the lumen — blood and tissue must not
    # overlap, or stationary scatterers would sit in the flow region and the wall
    # filter would have nothing to remove there.
    tissue = np.column_stack(
        [
            rng.uniform(*BOX_MM["x"], N_TISSUE),
            rng.uniform(*BOX_MM["y"], N_TISSUE),
            rng.uniform(*BOX_MM["z"], N_TISSUE),
        ]
    )
    d = tissue - VESSEL_CENTER_MM
    along = d @ FLOW_DIR
    in_lumen = (
        np.linalg.norm(d - along[:, None] * FLOW_DIR, axis=1) < VESSEL_RADIUS_MM
    ) & (np.abs(along) < VESSEL_LENGTH_MM / 2)
    tissue = tissue[~in_lumen]
    amp_tissue = rng.standard_normal(len(tissue)).astype(np.float32)

    def blood_at(m):
        """Blood positions (mm) at emission `m` — the whole motion model.

        Scatterers that run off the end of the tube are re-injected at the other
        end, which keeps the vessel uniformly full for the entire acquisition
        instead of slowly draining it.
        """
        s = s0 + v_blood * 1e3 * m / prf_emission
        s = (s + VESSEL_LENGTH_MM / 2) % VESSEL_LENGTH_MM - VESSEL_LENGTH_MM / 2
        return VESSEL_CENTER_MM + s[:, None] * FLOW_DIR + offset

    positions = np.stack(
        [np.vstack([tissue, blood_at(m)]) for m in range(n_emissions)]
    ).astype(np.float32)
    amplitudes = np.concatenate([amp_tissue, amp_blood])
    truth = {
        "n_tissue": len(tissue),
        "n_blood": N_BLOOD,
        "v_blood": v_blood,
        "radius_mm": radius,
    }
    return positions, amplitudes, truth


# %% The processing every step shares: beamform, then the Doppler chain.
def _one_event_coords(coords, events):
    """Time axis of a subset of emissions (an index slice or list)."""
    return {"dt": coords["dt"], "t0_per_event": coords["t0_per_event"][events]}


def beamform_compound(rf, coords, frame_events, probe, ensemble):
    """Arms B and C: the N_ANGLES plane waves of each frame summed coherently, frames
    kept apart (each frame is one slow-time sample). Returns (ensemble, Nx, Nz), x, z."""
    frames = []
    for k in range(ensemble):
        frame = slice(k * N_ANGLES, (k + 1) * N_ANGLES)
        volume, axes = das_volume(
            rf[frame],
            _one_event_coords(coords, frame),
            frame_events,
            probe,
            GRID_MM,
            c=C,
            fnum=1.0,
        )
        frames.append(volume[:, 0, :])
    return np.stack(frames), axes["x_mm"], axes["z_mm"]


def beamform_lines(rf, coords, line_events, probe, ensemble, n_frames=None):
    """Arm A: each focused transmit beamformed onto its own line (voxel column); the
    packet on a line is its slow time. Returns (n_frames, N_LINES, Nz), x, z."""
    x_lines = line_positions_mm()
    columns = []
    for i, x_line in enumerate(x_lines):
        line_grid = dict(GRID_MM, x_extent=[float(x_line), float(x_line) + DX_MM])
        packet = []
        for e in range(n_frames or ensemble):
            n = slice(i * ensemble + e, i * ensemble + e + 1)
            volume, axes = das_volume(
                rf[n],
                _one_event_coords(coords, n),
                [line_events[i]],
                probe,
                line_grid,
                c=C,
                fnum=1.0,
            )
            packet.append(volume[0, 0, :])
        columns.append(np.stack(packet))  # (n_frames, Nz)
    return np.stack(columns, axis=1), x_lines, axes["z_mm"]


def doppler_chain(beamformed, wall_order=0):
    """Beamformed frames (ensemble, Nx, Nz) -> IQ, wall-filtered IQ, axial velocity
    (m/s), flow power, and the echo frequency used.

    The echo frequency is measured on the BEAMFORMED lines: delay-and-sum low-passes the
    echo, and every velocity scales as 1 / f. The search band scales with the probe.
    Wall filter order 0 subtracts the ensemble mean, exactly what is still in this
    phantom; real tissue motion would need a higher order."""
    fs_depth = C / (2.0 * (GRID_MM["dz"] * 1e-3))  # a depth sample is a round trip
    f_echo = echo_center_frequency(
        beamformed, 1.0 / fs_depth, band=(0.3 * FC, 1.7 * FC)
    )
    iq = rf2iq(beamformed, fs=fs_depth, fc=f_echo, axis=-1)
    iq_flow = wfilt(iq, method="poly", order=wall_order, axis=0)
    v_map, power = iq2doppler(iq_flow, PRF_DOPPLER, f_echo, c=C)
    return iq, iq_flow, v_map, power, f_echo


def vessel_truth(x_mm, z_mm):
    """Lumen mask, distance to the vessel axis (mm) and the true axial velocity (m/s)
    at every voxel of the image plane (y = 0)."""
    xx, zz = np.meshgrid(x_mm, z_mm, indexing="ij")
    pts = np.stack([xx, np.zeros_like(xx), zz], axis=-1) - VESSEL_CENTER_MM
    along = pts @ FLOW_DIR
    radial = np.linalg.norm(pts - along[..., None] * FLOW_DIR, axis=-1)
    lumen = (radial < VESSEL_RADIUS_MM) & (np.abs(along) < VESSEL_LENGTH_MM / 2)
    v_true = V_PEAK * (1.0 - (radial / VESSEL_RADIUS_MM) ** 2) * np.cos(THETA)
    return lumen, radial, v_true


# %% Print the design numbers, then show the setup in 3-D.
def describe():
    """Print the numbers that decide whether the comparison is well posed."""
    print(
        f"Probe      : {N_ELEMENTS} elements, pitch {PITCH_MM:.3f} mm "
        f"({PITCH_MM / LAMBDA_MM:.2f} lambda) at {FC / 1e6:.0f} MHz"
    )
    probe = make_probe()
    elev_slice = LAMBDA_MM * probe.elevation_focus_depth_mm / ELEMENT_HEIGHT_MM
    print(
        f"Elevation  : {ELEMENT_HEIGHT_MM:.1f} mm aperture, lens radius "
        f"{ELEVATION_FOCUS_MM:.1f} mm -> line focus at "
        f"{probe.elevation_focus_depth_mm:.2f} mm"
    )
    print(
        f"  -> slice ~lambda*z/H = {elev_slice:.2f} mm against a "
        f"{2 * VESSEL_RADIUS_MM:.1f} mm lumen "
        f"({elev_slice / (2 * VESSEL_RADIUS_MM):.2f} of it)"
    )
    print()
    print("Sequences (all share one Doppler PRF, so one velocity scale):")
    print(
        f"  A conventional : {N_LINES} focused lines x {E_SHORT} "
        f"= {N_EMISSIONS_A:5d} emissions"
    )
    print(
        f"  B ultrafast    : {N_ANGLES} angles x {E_SHORT} "
        f"= {N_EMISSIONS_B:5d} emissions   -> {SPEEDUP:.1f}x fewer"
    )
    print(
        f"  C sensitivity  : {N_ANGLES} angles x {E_LONG} "
        f"= {N_EMISSIONS_C:5d} emissions   (A's budget, {E_LONG // E_SHORT}x "
        "the ensemble)"
    )
    print()
    # The design rule of the method: angles are bought with the PRF the depth
    # allows, and paid for out of the velocity scale.
    print(
        f"Design rule: N_angles = PRF_max/PRF_doppler = {PRF_MAX / 1e3:.1f} kHz / "
        f"{PRF_DOPPLER / 1e3:.1f} kHz = {PRF_MAX / PRF_DOPPLER:.1f}"
    )
    if N_ANGLES > PRF_MAX / PRF_DOPPLER:
        print(f"  !! {N_ANGLES} angles exceed the depth budget - lower PRF_DOPPLER")
    else:
        print(
            f"  -> {N_ANGLES} angles fit (emission PRF {PRF_EMISSION / 1e3:.1f} kHz "
            f"<= PRF_max {PRF_MAX / 1e3:.1f} kHz at {Z_MAX_MM:.0f} mm)"
        )
    print()
    print(f"Flow       : {V_PEAK * 100:.0f} cm/s peak, {THETA_DEG:.0f} deg to the beam")
    print(
        f"  -> axial component {V_AXIAL_TRUE * 100:.1f} cm/s  <- the truth to recover"
    )
    print(f"  -> v_nyquist = c*PRF_doppler/(4*fc) = {V_NYQUIST * 100:.1f} cm/s")
    if abs(V_AXIAL_TRUE) >= V_NYQUIST:
        print("  !! ALIASED: raise PRF_DOPPLER, use fewer angles, or slow the flow")
    else:
        print(f"  -> headroom x{V_NYQUIST / abs(V_AXIAL_TRUE):.2f}")


if __name__ == "__main__":
    describe()
    positions, amplitudes, truth = build_phantom(4, PRF_EMISSION)
    print(
        f"\nPhantom    : {truth['n_tissue']} tissue + {truth['n_blood']} blood scatterers"
    )

    sim, tx, _ = build_simulator()
    if SAVE_FIG:
        FIG_FOLDER.mkdir(exist_ok=True)
    # A moving cloud is previewed at its FIRST emission.
    sim.show(
        positions,
        amplitudes,
        TX_color="blue",
        legend=False,
        save_path=str(FIG_FOLDER / "flow_setup.png") if SAVE_FIG else None,
    )
