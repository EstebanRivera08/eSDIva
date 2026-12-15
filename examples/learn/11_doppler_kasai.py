"""Learn 11 — Doppler: blood velocity from the phase of beamformed IQ.

What we have: the complex (IQ) image of Learn 09–10. Its magnitude is the B-mode, its
phase says where the echo sits inside the wavelength (Learn 06). What we change: we
fire the *same* plane wave K times, every T = 1/PRF seconds (the "Doppler packet"),
while some scatterers move. What we do: watch the phase of one pixel from shot to shot.

**Why the phase turns.** Between two shots a scatterer moving towards the probe at
speed v gets closer by Δz = v·T. The round trip is 2·Δz shorter, so its echo arrives
earlier by

    Δτ = 2·v·T / c

and its IQ phase turns by Δφ = 2π·f0·Δτ = 4π·f0·v·T / c per shot. Along the "slow
time" (shot after shot) a pixel of moving blood is a phasor turning at a fixed rate;
a pixel of still tissue does not turn. Turning per second, this is the classic Doppler
frequency f_D = Δφ / (2π·T) = 2·f0·v / c.

**Measuring the turn: the Kasai estimator.** Multiply each sample by the conjugate of
the previous one: the amplitudes multiply and the phases subtract, leaving Δφ. Sum
over the packet first (noise averages out), then take the angle (Namekawa 1982, Kasai
1985):

    R1 = Σ_k  IQ_k* · IQ_(k+1)          (lag-one autocorrelation)
    v  = c · PRF / (4π·f0) · angle(R1)   (positive = towards the probe)

f0 must be the centre frequency of the *beamformed echo*, which is lower than the
probe's nominal frequency; the lesson measures it, and shows the error otherwise.

**The speed limit.** angle() lives in (−π, π]: a turn larger than half a circle per
shot reads as a turn the other way. The largest speed measured correctly is

    v_max = c · PRF / (4·f0)

Faster blood "aliases" to the wrong sign. A higher PRF or a lower f0 raises the limit.

**Power Doppler.** The mean of |IQ|² over the packet shows *where* there is signal,
without its direction: the incoherent sum of Learn 10, now along slow time.

You will see: a moving and a still block of scatterers, the slow-time phasor of one
pixel of each, the velocity map, and the measured speed against the truth.

Docs: https://estebanrivera08.github.io/eSDIva/user-guide/reception/
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import hilbert

from esdiva.beamforming import das_volume
from esdiva.reception import Reception
from esdiva.transducers import LinearArrayTransducer
from esdiva.utilities import tone_burst

FC_HZ = 5e6
FS = 50e6
C = 1540.0
PRF = 5e3  # Shots per second; T = 0.2 ms between shots.
K = 12  # Shots in the Doppler packet.
V_TRUE = 0.2  # m/s towards the probe.

# %% Probe and one 0° plane wave, fired K times
probe = LinearArrayTransducer(
    n_elements=64,
    element_width_mm=0.25,
    element_height_mm=5.0,
    kerf_mm=0.05,
    no_sub_x=1,
    no_sub_y=4,
    frequency_Hz=FC_HZ,
)
probe.impulse_response = tone_burst(FC_HZ, n_cycles=2, fs=FS)
probe.compute_delays(angle_steering_deg=0.0)
event = {
    "delays": np.asarray(probe.delays, np.float32).copy(),
    "apodization": np.ones(64, np.float32),
    "angles_deg": 0.0,
}

# %% Two blocks of random scatterers: the left one moves up, the right one is still
rng = np.random.default_rng(0)
n = 60
moving = np.column_stack(
    [rng.uniform(-3, -0.5, n), np.zeros(n), rng.uniform(18, 22, n)]
)
still = np.column_stack([rng.uniform(0.5, 3, n), np.zeros(n), rng.uniform(18, 22, n)])
dz_mm = V_TRUE / PRF * 1e3  # Displacement per shot: 0.04 mm.
# One scatterer cloud per shot: the moving block rises (z decreases) by dz each time.
positions = np.stack(
    [np.vstack([moving - [0, 0, k * dz_mm], still]) for k in range(K)]
).astype(np.float32)

# %% Check the motion: every shot's scatterers, coloured by shot number
fig, ax = plt.subplots(figsize=(6, 4.5))
colors = plt.cm.viridis(np.linspace(0, 1, K))
for k in range(K):
    ax.plot(positions[k, :, 0], positions[k, :, 2], ".", ms=3, color=colors[k])
fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(1, K), "viridis"), ax=ax, label="shot")
ax.set(xlabel="x (mm)", ylabel="Depth (mm)", aspect="equal",
       title=f"Left block rises {dz_mm * 1e3:.0f} µm per shot, right block still")  # fmt: skip
ax.invert_yaxis()
plt.show()

sim = Reception(
    probe, probe.copy(), c=C, fs=FS, excitation=tone_burst(FC_HZ, n_cycles=1, fs=FS)
)
rf, coords = sim.sequence_rf(positions, np.ones(2 * n, np.float32), [event] * K)

# %% Beamform each shot to a complex image (Learn 09): the slow-time IQ stack
grid = {"x_extent": [-4, 4], "y_extent": [-0.05, 0.05], "z_extent": [17, 23],
        "dx": 0.1, "dy": 0.1, "dz": 0.05}  # fmt: skip
analytic = hilbert(rf, axis=-1)  # Learn 06: I + jQ along time.
t0 = coords.get("t0_per_event", [coords["t0"]] * K)
iq = []
for k in range(K):  # das_volume sums its events, so one call per shot keeps them apart.
    shot = {"t0": t0[k], "dt": coords["dt"]}
    I_re, axes = das_volume(analytic[k : k + 1].real, shot, [event], probe, grid, c=C)
    Q_im, _ = das_volume(analytic[k : k + 1].imag, shot, [event], probe, grid, c=C)
    iq.append((I_re + 1j * Q_im)[:, 0, :])
iq = np.stack(iq)  # (K, Nx, Nz): slow time first.
x, z = axes["x_mm"], axes["z_mm"]

# %% Which frequency? Measure it on the beamformed image, not the probe's datasheet
# The phase turns by 4π·f·v·T/c with f the frequency the echo *really* has. Pulse-echo
# filtering and DAS lower it below the 5 MHz of the probe. Measure it along depth with
# the same lag-one trick (one depth step dz is a round trip of 2·dz/c in time).
dt_depth = 2 * (z[1] - z[0]) * 1e-3 / C
f_echo = np.angle(np.sum(np.conj(iq[:, :, :-1]) * iq[:, :, 1:])) / (
    2 * np.pi * dt_depth
)
print(f"Echo centre frequency: {f_echo / 1e6:.2f} MHz (probe: {FC_HZ / 1e6:.0f} MHz)")

# %% Kasai: lag-one autocorrelation along slow time, then its angle
r1 = np.sum(np.conj(iq[:-1]) * iq[1:], axis=0)
velocity = C * PRF / (4 * np.pi * f_echo) * np.angle(r1)  # m/s, + = towards the probe.
power = np.mean(np.abs(iq) ** 2, axis=0)  # Power Doppler.
power_db = 10 * np.log10(power / power.max())

inside = power_db > -20
left = inside & (x[:, None] < -0.8)
right = inside & (x[:, None] > 0.8)
v_left, v_right = np.median(velocity[left]), np.median(velocity[right])
v_max = C * PRF / (4 * f_echo)
print(f"v_max = c·PRF/(4·f) = {v_max:.3f} m/s")
print(
    f"Moving block: {v_left:.3f} m/s (true {V_TRUE})   still block: {v_right:.3f} m/s"
)
print(
    f"With f = 5 MHz instead, the moving block would read {v_left * f_echo / FC_HZ:.3f} m/s"
)
assert abs(v_left - V_TRUE) < 0.05 * V_TRUE and abs(v_right) < 0.01

# %% Plot: phasors along slow time, velocity map, estimate vs truth
iz = np.argmin(np.abs(z - 20))
fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(16, 4.8))
for x0, label, color in ((-1.75, "moving pixel", "C3"), (1.75, "still pixel", "C0")):
    p = iq[:, np.argmin(np.abs(x - x0)), iz]
    p = p / np.abs(p).max()
    ax0.plot(p.real, p.imag, "o-", color=color, label=label)
    ax0.annotate("shot 1", (p[0].real, p[0].imag), fontsize=8)
ax0.set(xlabel="I", ylabel="Q", title="One pixel, shot after shot", aspect="equal")
ax0.legend(fontsize=8)

extent = [x[0], x[-1], z[-1], z[0]]
ax1.imshow(power_db.T, cmap="gray", vmin=-40, extent=extent)
shown = ax1.imshow(np.where(inside, velocity, np.nan).T, cmap="RdBu_r",
                   vmin=-v_max, vmax=v_max, extent=extent)  # fmt: skip
fig.colorbar(shown, ax=ax1, label="velocity (m/s), red = towards the probe")
ax1.set(xlabel="x (mm)", ylabel="Depth (mm)", title="Kasai velocity on power Doppler")

bins = np.linspace(-v_max, v_max, 41)
ax2.hist(velocity[left], bins=bins, color="C3", alpha=0.7, label="moving block")
ax2.hist(velocity[right], bins=bins, color="C0", alpha=0.7, label="still block")
ax2.axvline(V_TRUE, color="k", ls="--", label="true speed")
ax2.set(xlabel="velocity (m/s)", ylabel="pixels", title="Estimate vs truth")
ax2.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to look at.** The moving pixel's phasor turns by about the same angle every
# shot; the still one stays in place. The Kasai map is red on the moving block and
# white on the still one, and the measured speed matches the truth once the echo's
# real centre frequency is used (with the nominal 5 MHz it reads about 27 % low).
#
# **Try this.** Set `V_TRUE = 0.7` (above the printed v_max, 0.53 m/s): the block turns blue, the wrong sign:
# this is aliasing. Double `PRF` and it is right again. Set `K = 2`: a single product,
# a noisier map.
#
# **What real blood adds.** Real vessels sit inside bright, almost still tissue, so a
# *clutter filter* along slow time (a high-pass or an SVD filter) removes the tissue
# before Kasai. And the probe only sees the axial part of the motion, v·cos θ.
#
# **Where next.** Advanced study `03_flow_doppler` builds a vessel phantom, compounds
# tilted plane waves for each Doppler image, filters the tissue and compares with
# line-by-line Doppler. `05_vector_flow_spiral` combines several beam directions to
# recover the full velocity vector. Learn 12 turns to a 2-D probe with only 2·N wires.
