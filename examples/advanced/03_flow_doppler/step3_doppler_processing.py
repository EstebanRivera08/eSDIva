"""
Step 3 — beamform the three sequences and estimate velocity with one chain.

Only the transmit differs between the sequences, so everything after it is the same:
RF2IQ on every channel (Learn 06) -> DAS (Learn 09) -> SVD clutter filter -> echo
centre frequency and Kasai (Learn 11). The results are stored for step 4.

How each sequence becomes a Doppler packet (K beamformed IQ images):

- A, conventional: a focused transmit lights one line, so its echoes are beamformed
  onto that line only; the 8 emissions on a line are its packet.
- B and C, ultrafast: every emission lights the whole box. The N_ANGLES plane waves of
  one image are summed coherently (Learn 10), and each image is one sample of slow
  time. Images are never summed together: that would average away the flow phase.

The echo centre frequency is measured on the beamformed IQ, not taken from the probe
(Learn 11): every velocity scales as 1/f.

Run with:
    uv run examples/advanced/03_flow_doppler/step3_doppler_processing.py
"""

# %% Setup.
import json

import numpy as np
from step1_define_flow_phantom import (
    ARMS,
    C,
    CLUTTER_ROI_MM,
    E_LONG,
    E_SHORT,
    GATE_MM,
    IQ_FILE,
    METRICS_FILE,
    PRF_DOPPLER,
    RF_DIRS,
    SPEEDUP,
    V_AXIAL_TRUE,
    VESSEL_RADIUS_MM,
    beamform_compound,
    beamform_lines,
    compound_events,
    doppler_chain,
    focused_events,
    make_probe,
    vessel_truth,
)

from esdiva.io import RFDataset
from esdiva.utilities import add_noise, rf_rms

# Receiver noise. eSDIva's RF is noiseless, and without noise a longer ensemble has
# nothing to average down. The noise belongs to the receiver, not to the sequence, so
# one level (set once, from the first arm) is used for all three arms.
NOISE_SNR_DB = 6.0  # single-emission channel SNR, referenced to the tissue echo

probe = make_probe()
_, frame_events = compound_events(probe, 1)
# The same events the acquisition fired: DAS reads each transmit's arrival time from
# its delays (and, for the focused lines, from their focus).
line_events = focused_events(probe, 1)  # one per line


# %% Spectral Doppler at one gate: the velocity spectrum of one pixel's packet.
def doppler_spectrum(iq_gate, f_echo, nfft=256):
    """Velocity axis (m/s, ascending, + = deeper) and power spectrum (peak 1) of one
    pixel's packet. Each scatterer in the pixel turns the phase at its own rate, so the
    spectrum is the distribution of their velocities; zero-padding to `nfft` only
    interpolates it onto a readable axis."""
    spectrum = np.abs(np.fft.fft(iq_gate * np.hanning(len(iq_gate)), nfft)) ** 2
    # Phase turn -4π·f·v_z·T/c (Learn 11): slow-time frequency -2·f·v_z/c.
    v_axis = -np.fft.fftfreq(nfft, 1 / PRF_DOPPLER) * C / (2 * f_echo)
    order = np.argsort(v_axis)
    return v_axis[order], spectrum[order] / spectrum.max()


def top_velocity(v_axis, spectrum, threshold=0.5):
    """Fastest velocity whose power is above `threshold` x peak: the clinical peak read
    (the mean of a laminar profile sits well below its peak). NaN if none."""
    fast = v_axis[(v_axis > 0) & (spectrum >= threshold)]
    return float(fast.max()) if fast.size else float("nan")


# %% One arm: beamform, Doppler chain, then score against the known flow.
def nearest(axis, value):
    return int(np.argmin(np.abs(axis - value)))


def radial_profile(field, lumen, radial_mm, n_bands=6):
    """Mean of `field` in equal radial bands across the lumen, axis outwards."""
    edges = np.linspace(0.0, VESSEL_RADIUS_MM, n_bands + 1)
    return np.array(
        [
            field[lumen & (radial_mm >= lo) & (radial_mm < hi)].mean()
            for lo, hi in zip(edges[:-1], edges[1:])
        ]
    )


def gate_spectrum(iq_flow, x_mm, z_mm, ensemble, f_echo):
    """Doppler spectrum at the sample gate, averaged over a 3 x 7 voxel block (one voxel
    of an 8-sample ensemble is mostly estimator variance), and its -6 dB top velocity."""
    gx, gz = nearest(x_mm, GATE_MM[0]), nearest(z_mm, GATE_MM[1])
    block = iq_flow[:, gx - 1 : gx + 2, gz - 3 : gz + 4].reshape(ensemble, -1)
    spectra = [doppler_spectrum(block[:, j], f_echo) for j in range(block.shape[1])]
    v_axis = spectra[0][0]
    spectrum = np.mean([sp for _, sp in spectra], axis=0)
    spectrum /= spectrum.max()
    return (
        v_axis,
        spectrum,
        top_velocity(v_axis, spectrum, threshold=0.5),
        (gx, gz),
    )


def tissue_suppression_db(iq, iq_flow, x_mm, z_mm):
    """Power left by the wall filter in a tissue-only patch (dB)."""
    cx, cz = nearest(x_mm, CLUTTER_ROI_MM[0]), nearest(z_mm, CLUTTER_ROI_MM[1])
    patch = (slice(None), slice(max(cx - 4, 0), cx + 5), slice(max(cz - 8, 0), cz + 9))
    return 10 * np.log10(
        (np.abs(iq_flow[patch]) ** 2).mean() / (np.abs(iq[patch]) ** 2).mean()
    )


def process_arm(arm, rf, coords):
    """Beamform one arm, run the Doppler chain, score it. Returns (results, metrics)."""
    ensemble = ARMS[arm]["ensemble"]
    if arm == "A":
        beamformed, x_mm, z_mm = beamform_lines(
            rf, coords, line_events, probe, ensemble
        )
    else:
        beamformed, x_mm, z_mm = beamform_compound(
            rf, coords, frame_events, probe, ensemble
        )
    iq, iq_flow, v_map, power, f_echo = doppler_chain(beamformed)
    v_axis, spectrum, v_edge, gate = gate_spectrum(
        iq_flow, x_mm, z_mm, ensemble, f_echo
    )

    # Every arm is scored over the same geometric lumen (not its own power mask, which
    # would judge a less sensitive arm on its brightest voxels only). The image plane
    # cuts the vessel along a diameter, so the true mean is (2/3) of the axial peak.
    lumen, radial_mm, v_true = vessel_truth(x_mm, z_mm)
    core, wall = (
        lumen & (radial_mm < 0.4 * VESSEL_RADIUS_MM),
        lumen & (radial_mm > 0.8 * VESSEL_RADIUS_MM),
    )
    floor = np.median(
        power[~lumen]
    )  # the arm's own flow-power floor, outside the lumen
    results = {
        "v_map": v_map,
        "power": power,
        "mask": power > 0.05 * power.max(),
        "v_axis": v_axis,
        "spectrum": spectrum,
        "iq": iq,
        "iq_flow": iq_flow,
        "x_mm": x_mm,
        "z_mm": z_mm,
        "gate": gate,
        # Measured against the parabola that built the phantom (drawn in step 4).
        "profile_measured": radial_profile(v_map, lumen, radial_mm),
        "profile_true": radial_profile(v_true, lumen, radial_mm),
    }
    metrics = {
        "label": ARMS[arm]["label"],
        "n_emissions": int(ARMS[arm]["n_emissions"]),
        "ensemble": int(ensemble),
        "f_echo_Hz": float(f_echo),
        "v_gate_m_s": float(v_map[gate]),
        "v_edge_m_s": float(v_edge),
        "v_roi_mean_m_s": float(np.mean(v_map[lumen])),
        "v_roi_true_m_s": float(v_true[lumen].mean()),
        # Scatter over the same lumen: with identical flow, a noisier estimate spreads more.
        "v_std_m_s": float(np.std(v_map[lumen])),
        # Share of the lumen whose flow power stands 10x above the arm's own floor.
        "detected_frac": float(np.mean(power[lumen] > 10.0 * floor)),
        "psf_core_ratio": float(v_map[core].mean() / v_true[core].mean()),
        "psf_wall_ratio": float(v_map[wall].mean() / v_true[wall].mean()),
        "flow_voxels": int(results["mask"].sum()),
        "wall_filter_tissue_dB": float(tissue_suppression_db(iq, iq_flow, x_mm, z_mm)),
    }
    return results, metrics


# %% Run every arm with the same receiver noise.
results, metrics = {}, {}
noise_reference = None
noise_rng = np.random.default_rng(11)
for arm in ("A", "B", "C"):
    if not RF_DIRS[arm].exists():
        raise SystemExit(f"No RF at {RF_DIRS[arm]} — run step2_acquire_RF.py first.")
    rf, coords = RFDataset(RF_DIRS[arm]).load_all()
    if noise_reference is None:
        noise_reference = rf_rms(rf)
    rf = add_noise(rf, NOISE_SNR_DB, reference=noise_reference, rng=noise_rng)
    results[arm], metrics[arm] = process_arm(arm, rf, coords)

# %% The paper's claims, checked.
truth = V_AXIAL_TRUE
V_ROI_TRUE = metrics["A"]["v_roi_true_m_s"]  # identical for every arm
print(f"True vessel mean over the image plane: {V_ROI_TRUE * 100:.2f} cm/s")
print(
    f"{'sequence':<26}{'emissions':>10}{'mean':>8}{'scatter':>9}"
    f"{'detected':>10}{'echo f':>9}"
)
for arm in ("A", "B", "C"):
    m = metrics[arm]
    print(
        f"{m['label']:<26}{m['n_emissions']:>10}"
        f"{m['v_roi_mean_m_s'] * 100:>8.2f}{m['v_std_m_s'] * 100:>9.2f}"
        f"{100 * m['detected_frac']:>9.0f}%{m['f_echo_Hz'] / 1e6:>6.2f} MHz"
    )

d_ab = abs(metrics["B"]["v_roi_mean_m_s"] - metrics["A"]["v_roi_mean_m_s"])
print("Claim 1: the same flow with fewer emissions.")
print(f"  ultrafast uses {SPEEDUP:.1f}x fewer emissions than conventional")
print(
    f"  vessel-mean velocities agree to {d_ab * 100:.2f} cm/s "
    f"({100 * d_ab / abs(V_ROI_TRUE):.1f}% of the true vessel mean)"
)

# The resolution cell is a sizeable fraction of the lumen, so every voxel
# averages its neighbourhood: the measured profile comes out flatter than the
# true parabola - too slow on the axis, too fast at the wall - which pulls the
# vessel mean below the truth. Measured, not assumed: a uniform scale error
# would give the same ratio at both radii, and it does not.
core_r, wall_r = metrics["C"]["psf_core_ratio"], metrics["C"]["psf_wall_ratio"]
print("The profile is flattened, not scaled:")
print(f"  vessel core (r<0.4R) reads {core_r:.2f}x the true velocity there")
print(f"  vessel wall (r>0.8R) reads {wall_r:.2f}x")

print("Claim 2: the same budget buys sensitivity instead.")
print(
    f"  arm C spends arm A's {metrics['A']['n_emissions']} emissions on a "
    f"{E_LONG // E_SHORT}x longer ensemble"
)
print(
    f"  velocity spread {metrics['B']['v_std_m_s'] * 100:.2f} -> "
    f"{metrics['C']['v_std_m_s'] * 100:.2f} cm/s, "
    f"detection {100 * metrics['B']['detected_frac']:.0f}% -> "
    f"{100 * metrics['C']['detected_frac']:.0f}%"
)

# Both compounded arms must recover the same flow as the conventional reference,
# and every arm must land near the known truth. A sign error, a wrong centre
# frequency or a mis-scaled PRF in any arm breaks these.
for arm in ("A", "B", "C"):
    m = metrics[arm]
    assert m["v_roi_mean_m_s"] > 0, (
        f"arm {arm}: flow recedes, velocity must be positive"
    )
    assert 0.6 * V_ROI_TRUE < m["v_roi_mean_m_s"] < 1.3 * V_ROI_TRUE, (
        f"arm {arm} vessel-mean velocity {m['v_roi_mean_m_s'] * 100:.1f} cm/s "
        f"should track the true vessel mean {V_ROI_TRUE * 100:.1f} cm/s"
    )
    # The maximum-velocity envelope is only asserted where the ensemble can
    # support it. Eight slow-time samples cannot resolve a spectral edge against
    # noise - a real pulsed-wave system builds its spectrogram from hundreds of
    # samples - so for arms A and B the envelope is reported, not tested.
    if m["ensemble"] >= 32:
        assert 0.6 * truth < m["v_edge_m_s"] < 1.5 * truth, (
            f"arm {arm} envelope {m['v_edge_m_s'] * 100:.1f} cm/s should track "
            f"the known peak {truth * 100:.1f} cm/s"
        )
assert d_ab < 0.3 * abs(V_ROI_TRUE), (
    "ultrafast and conventional must agree: that is the paper's claim"
)
# Claim 2: the same emission budget, spent on ensemble instead of on scanning
# lines, must produce a measurably tighter velocity estimate.
assert metrics["C"]["v_std_m_s"] < 0.8 * metrics["B"]["v_std_m_s"], (
    f"arm C's longer ensemble should tighten the estimate: "
    f"{metrics['C']['v_std_m_s'] * 100:.2f} vs {metrics['B']['v_std_m_s'] * 100:.2f} cm/s"
)
print("Both claims hold.")

# %% Save the maps and numbers for step 4.
IQ_FILE.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(
    IQ_FILE,
    **{
        f"{arm}_{k}": v
        for arm, r in results.items()
        for k, v in r.items()
        if k not in ("gate",)
    },
    **{f"{arm}_gate": np.array(r["gate"]) for arm, r in results.items()},
)
METRICS_FILE.write_text(
    json.dumps(
        {
            "arms": metrics,
            "truth_m_s": float(truth),
            "speedup": float(SPEEDUP),
            "v_nyquist_m_s": float(C * PRF_DOPPLER / (4.0 * metrics["B"]["f_echo_Hz"])),
        },
        indent=2,
    )
)
