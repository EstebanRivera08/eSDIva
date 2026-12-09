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
import numpy as np
from step1_define_flow_phantom import (
    ARMS,
    E_LONG,
    OUT_DIR,
    PRF_EMISSION,
    RF_DIRS,
    THETA,
    V_PEAK,
    VESSEL_RADIUS_MM,
    beamform_compound,
    build_phantom,
    build_simulator,
    compound_events,
    doppler_chain,
    make_probe,
    vessel_truth,
)

from esdiva.io import RFDataset
from esdiva.utilities import add_noise, rf_rms

ARM = "C"  # longest ensemble = least estimator variance, cleanest budget
ENSEMBLE = ARMS[ARM]["ensemble"]
PLUG_DIR = OUT_DIR / "RF_plug"

probe = make_probe()
_, frame_events = compound_events(probe, 1)


# %% The same beamforming and Doppler chain as step 3.
def process(rf, coords, wall_order=0):
    """Axial velocity map, flow power and the image axes of one ultrafast acquisition."""
    frames, x_mm, z_mm = beamform_compound(rf, coords, frame_events, probe, ENSEMBLE)
    _, _, v, p, _ = doppler_chain(frames, wall_order)
    return v, p, x_mm, z_mm


# %% The Poiseuille acquisition of step 2 (long packet), without noise.
rf_par, coords_par = RFDataset(RF_DIRS[ARM]).load_all()
v_par, p_par, x_mm, z_mm = process(rf_par, coords_par)
roi, radial, v_true_par = vessel_truth(x_mm, z_mm)
v_true_plug = np.full_like(v_true_par, V_PEAK * np.cos(THETA))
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
def report(label, v, p, truth, weights=None):
    """Print the vessel-mean measured speed against the truth; return their ratio."""
    mean = np.average(v[roi], weights=None if weights is None else weights[roi])
    print(f"  {label:<36}{mean * 100:>9.2f}{truth * 100:>8.2f}{mean / truth:>8.2f}")
    return mean / truth


print(f"{'':38}{'measured':>10}{'truth':>8}{'ratio':>8}")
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
