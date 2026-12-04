"""
Step 5 — where does the vessel-mean velocity deficit come from? A measured budget.

The colour Doppler maps read the vessel mean a little below the known truth.
That is not a calibration error to be tuned away: it is the sum of several
effects, and this script measures each one with its own control.

Four candidates, and the control that isolates each:

  N  NOISE. Voxels whose flow signal is buried return a near-random phase, i.e.
     a velocity scattered about zero, which drags an unweighted spatial mean
     down. ISOLATED BY: processing the same RF with and without added noise.
  P  LOW-POWER VOXELS. Same mechanism without noise: weak voxels contribute
     poorly determined velocities. ISOLATED BY: power-weighting the spatial mean.
  W  WALL FILTER. An order-0 filter removes the slow-time mean and so attenuates
     the slowest flow hardest. ISOLATED BY: sweeping the filter order.
  G  VELOCITY GRADIENT INSIDE THE RESOLUTION CELL. The cell spans a range of
     true velocities, and the estimator returns their power-weighted mean, so
     the profile is smoothed. ISOLATED BY: a PLUG-flow control - identical
     phantom, geometry, sequence and processing, but every blood scatterer at
     ONE velocity, so there is no gradient left to smooth. Whatever deficit
     survives the plug control is NOT the gradient.

The plug control is simulated here (checkpointed, ~6 min) because it cannot be
derived from the existing data: it needs a different phantom.

Run with:
    uv run examples/advanced/03_flow_doppler/step5_error_budget.py
"""

# %% Setup.
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from doppler_tools import echo_center_frequency, iq2doppler, rf2iq, wfilt
from step1_define_flow_phantom import (
    ARMS,
    C,
    E_LONG,
    FLOW_DIR,
    FC,
    GRID_MM,
    N_ANGLES,
    OUT_DIR,
    PRF_DOPPLER,
    PRF_EMISSION,
    RF_DIRS,
    THETA,
    VESSEL_CENTER_MM,
    VESSEL_LENGTH_MM,
    VESSEL_RADIUS_MM,
    V_PEAK,
    build_phantom,
    build_simulator,
    compound_events,
    make_probe,
)

from esdiva.beamforming import das_volume
from esdiva.io import RFDataset
from esdiva.utilities import add_noise, rf_rms

ARM = "C"  # longest ensemble = least estimator variance, cleanest budget
ENSEMBLE = ARMS[ARM]["ensemble"]
PLUG_DIR = OUT_DIR / "RF_plug"

probe = make_probe()
_, frame_events = compound_events(probe, 1)


# %% The same Doppler chain as step 3, and the vessel truth.
def process(rf, coords, wall_order=0):
    """Beamform an ultrafast acquisition and estimate velocity + power."""
    frames = []
    for k in range(ENSEMBLE):
        sl = slice(k * N_ANGLES, (k + 1) * N_ANGLES)
        vol, gc = das_volume(
            rf[sl],
            {"dt": coords["dt"], "t0_per_event": coords["t0_per_event"][sl]},
            frame_events,
            probe,
            GRID_MM,
            c=C,
            fnum=1.0,
        )
        frames.append(vol[:, 0, :])
    # Measured on the BEAMFORMED lines, not the channel RF: delay-and-sum
    # low-passes the data, and every velocity scales as 1 / f_echo.
    bf = np.stack(frames)
    fs_depth = C / (2 * (GRID_MM["dz"] * 1e-3))
    # Band scaled to the probe, never absolute numbers: a band left over
    # from another probe truncates the echo and rescales every velocity.
    f_echo = echo_center_frequency(bf, 1.0 / fs_depth, band=(0.3 * FC, 1.7 * FC))
    iq = rf2iq(bf, fs=fs_depth, fc=f_echo, axis=-1)
    iq_flow = wfilt(iq, method="poly", order=wall_order, axis=0)
    v, p = iq2doppler(iq_flow, PRF_DOPPLER, f_echo, c=C)
    return v, p, gc["x_mm"], gc["z_mm"]


def lumen(x_mm, z_mm):
    """Lumen mask, per-voxel radius, and the true axial velocity of each profile."""
    xx, zz = np.meshgrid(x_mm, z_mm, indexing="ij")
    pts = np.stack([xx, np.zeros_like(xx), zz], axis=-1) - VESSEL_CENTER_MM
    along = pts @ FLOW_DIR
    radial = np.linalg.norm(pts - along[..., None] * FLOW_DIR, axis=-1)
    roi = (radial < VESSEL_RADIUS_MM) & (np.abs(along) < VESSEL_LENGTH_MM / 2)
    parabolic = V_PEAK * (1 - (radial / VESSEL_RADIUS_MM) ** 2) * np.cos(THETA)
    plug = np.full_like(parabolic, V_PEAK * np.cos(THETA))
    return roi, radial, parabolic, plug


# %% The Poiseuille acquisition of step 2 (long packet), without noise.
rf_par, coords_par = RFDataset(RF_DIRS[ARM]).load_all()
v_par, p_par, x_mm, z_mm = process(rf_par, coords_par)
roi, radial, v_true_par, v_true_plug = lumen(x_mm, z_mm)
truth_par = v_true_par[roi].mean()

# %% The plug-flow control: the same everything, every blood scatterer at one speed.
# Same phantom, geometry, sequence and processing; only the velocity PROFILE
# differs, so any deficit that survives here cannot be the velocity gradient.
if not PLUG_DIR.exists():
    print("Simulating the plug-flow control (a few minutes, saved for next time)")
    sim, tx, _ = build_simulator()
    events, _ = compound_events(tx, E_LONG)
    positions, amplitudes, _ = build_phantom(len(events), PRF_EMISSION, profile="plug")
    sim.sequence_rf(positions, amplitudes, events, out_path=PLUG_DIR)
rf_plug, coords_plug = RFDataset(PLUG_DIR).load_all()
v_plug, p_plug, _, _ = process(rf_plug, coords_plug)
truth_plug = v_true_plug[roi].mean()

# %% Mean measured speed over the vessel, against the truth.
print(f"{'':38}{'measured':>10}{'truth':>8}{'ratio':>8}")


def report(label, v, p, truth, weights=None):
    mean = np.average(v[roi], weights=None if weights is None else weights[roi])
    print(f"  {label:<36}{mean * 100:>9.2f}{truth * 100:>8.2f}{mean / truth:>8.2f}")
    return mean / truth


print("Poiseuille, no noise:")
r_plain = report("plain spatial mean", v_par, p_par, truth_par)
r_weighted = report("power-weighted mean", v_par, p_par, truth_par, weights=p_par)

noisy = add_noise(rf_par, 6.0, reference=rf_rms(rf_par), rng=11)
v_n, p_n, _, _ = process(noisy, coords_par)
print("Poiseuille, 6 dB receiver noise:")
r_noise = report("plain spatial mean", v_n, p_n, truth_par)
report("power-weighted mean", v_n, p_n, truth_par, weights=p_n)

print("Clutter filter order, no noise:")
orders = {}
for order in (0, 1, 2):
    v_o, p_o, _, _ = process(rf_par, coords_par, wall_order=order)
    orders[order] = report(f"order {order}", v_o, p_o, truth_par)

print("Plug flow, no noise (nothing to smooth):")
r_plug = report("plain spatial mean", v_plug, p_plug, truth_plug)
r_plug_w = report("power-weighted mean", v_plug, p_plug, truth_plug, weights=p_plug)

# %% What each effect costs, as a fraction of the true vessel mean.
print("Budget, in % of the true vessel mean:")
print(f"  noise (plain mean)              {100 * (r_noise - r_plain):+5.1f} %")
print(f"  power weighting                 {100 * (r_weighted - r_plain):+5.1f} %")
print(f"  clutter filter, order 0 vs 2    {100 * (orders[0] - orders[2]):+5.1f} %")
print(f"  smoothing of the profile        {100 * (r_weighted - r_plug_w):+5.1f} %")
print(f"  left in the plug control        {100 * (r_plug_w - 1.0):+5.1f} %")

# %% The profile across the vessel, from the axis to the wall.
print("Measured / true speed across the vessel:")
edges = np.linspace(0, VESSEL_RADIUS_MM, 6)
print(f"  {'r/R':>10}{'Poiseuille':>22}{'plug':>20}")
print(f"  {'':>10}{'true':>8}{'meas':>7}{'ratio':>7}{'true':>8}{'meas':>7}{'ratio':>7}")
for lo, hi in zip(edges[:-1], edges[1:]):
    band = roi & (radial >= lo) & (radial < hi)
    if not band.any():
        continue
    tp, mp = v_true_par[band].mean(), v_par[band].mean()
    tg, mg = v_true_plug[band].mean(), v_plug[band].mean()
    print(
        f"  {lo / VESSEL_RADIUS_MM:.2f}-{hi / VESSEL_RADIUS_MM:.2f}"
        f"{tp * 100:>8.2f}{mp * 100:>7.2f}{mp / tp:>7.2f}"
        f"{tg * 100:>8.2f}{mg * 100:>7.2f}{mg / tg:>7.2f}"
    )
