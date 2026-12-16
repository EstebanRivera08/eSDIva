"""Feature — Where does a lens cap's wave start? Its phase centre.

A flat element's wave starts at its centre when it fires, so a beamformer measures
every path from there. A curved element, such as a small lens cap on each cell of a
matrix, is different: a diverging cap sends a wave that looks as if it came from a
point *behind* the face. A beamformer must measure the paths from that point, and know
when the wave passed it, or every echo is mis-timed and the image defocuses.

For a spherical cap that point is the centre of the sphere. Most lenses are not
spheres: the cap of the multilens study (advanced `04_multilens`) was fitted to a
measured directivity and came out with a dimple in its centre. Fitting a circle to
such a shape puts the point in the wrong place.

eSDIva finds it from the cap's own field instead: its *phase centre*. `Emission`
gives the complex pressure on a far arc (30 Fresnel lengths D²/λ away); across the
main lobe that phase looks like a wave from one point on the axis, and a weighted fit
gives the point (`element_lens_centers`) and the time the wave passes it
(`element_lens_delays`). It takes about 0.1 s, once per cap, and every copy and every
`MatrixArrayTransducer(element=cap)` cell reuses it. `DAS` reads both.

You will see: the cap's profile with the two candidate points, how well each explains
the cap's far-field phase, and the point spread of a small matrix of these caps
beamformed three ways: flat cells at z = 0, the circle fit, the phase centre.
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np

from esdiva.beamforming import DAS, RF2IQ
from esdiva.emission import Emission
from esdiva.reception import Reception
from esdiva.transducers import MatrixArrayTransducer, RadialProfileTransducer

C, FC, FS = 1540.0, 1e6, 50e6  # λ = 1.54 mm.
DIAMETER_MM, PITCH_MM = 3.82, 5.48  # The multilens cap and grid.
COEFFS = [-0.29845, 0.52051, -0.22924, -0.00112, 0.00268]  # z = Σ c_k·r^2k (mm)
DEPTHS_MM = [20.0, 35.0]


def profile(r_mm):
    """The multilens cap: centre 0.3 mm below a ring at r ≈ 0.8 mm, rim 1 mm back."""
    return sum(c * np.asarray(r_mm, float) ** (2 * k) for k, c in enumerate(COEFFS))


cap = RadialProfileTransducer(
    diameter_mm=DIAMETER_MM, surface_sag_mm=profile, no_sub_diameter=40, frequency_Hz=FC
)

# %% Two candidate points: the circle fitted to the shape, and the field's phase centre
r = np.linspace(0, DIAMETER_MM / 2, 200)
z_face = profile(r) - profile(r).max()  # The highest point of the face sits at z = 0.
# Shape only: the circle through the profile, r² + (z − z_c)² = R², i.e.
# r² + z² = 2·z_c·z + const, a straight-line fit in z.
z_circle = np.linalg.lstsq(np.stack([z_face, np.ones_like(r)], 1), r**2 + z_face**2,
                           rcond=None)[0][0] / 2  # fmt: skip
z_phase = cap.element_lens_centers[0, 2] * 1e3  # From the cap's own field.
delay_us = cap.element_lens_delays[0] * 1e6
print(f"circle fit: z = {z_circle:+.2f} mm; phase centre: z = {z_phase:+.2f} mm, "
      f"passed at {delay_us:+.3f} µs ({delay_us * C * 1e-3:+.2f} mm of travel)")  # fmt: skip

# The circle fit's own timing: the wave leaves the face centre, |z_circle - z_face(0)|
# from its centre of curvature.
delay_circle_s = (z_circle - z_face[0]) * 1e-3 / C

# %% How well does each point explain the cap's far-field phase? (Emission, complex)
angles = np.radians(np.arange(0, 61, 1.0))
r_arc = 0.3  # m: 30 Fresnel lengths for this cap at 1 MHz.
arc = r_arc * np.stack([np.sin(angles), 0 * angles, np.cos(angles)], axis=1)
p = Emission(cap, c=C, monochromatic=True, complex_output=True, verbose=False)(arc * 1e3)[0]
w = 2 * np.pi * FC


def phase_error_deg(z_mm, delay_s):
    """Field phase minus the phase of a wave from (0, 0, z) passing it at `delay_s`,
    relative to the axis (a common offset does not matter to a beamformer)."""
    model = -w * (delay_s + np.linalg.norm(arc - [0, 0, z_mm * 1e-3], axis=1) / C)
    err = np.unwrap(np.angle(p * np.exp(-1j * model)))
    return np.degrees(err - err[0])


errors = {
    "face centre (z = 0)": phase_error_deg(0.0, 0.0),
    "circle fit": phase_error_deg(z_circle, delay_circle_s),
    "phase centre": phase_error_deg(z_phase, cap.element_lens_delays[0]),
}

# %% A small matrix of these caps: one point target per depth, four diverging transmits
n_side = 8
probe = {"flat cells at z = 0": None, "circle fit": cap, "phase centre": cap}


class CircleFitCaps(MatrixArrayTransducer):
    """The same caps, but timed from the circle fit (what the shape alone gives)."""

    @property
    def element_lens_centers(self):
        return self.element_centers + z_circle * 1e-3 * self.element_normals

    @property
    def element_lens_delays(self):
        return np.full(self.n_elements, delay_circle_s)


def matrix(kind, element):
    cls = CircleFitCaps if kind == "circle fit" else MatrixArrayTransducer
    return cls(
        n_elements_x=n_side, n_elements_y=n_side, element_width_mm=PITCH_MM,
        element_height_mm=PITCH_MM, kerf_x_mm=0.0, kerf_y_mm=0.0, frequency_Hz=FC,
        element=element,
    )  # fmt: skip


tx, rx = matrix("phase centre", cap), matrix("phase centre", cap)
burst = np.sin(2 * np.pi * FC * np.arange(0, 2 / FC, 1 / FS)) * np.hanning(int(2 * FS / FC))
tx.impulse_response = rx.impulse_response = tx.excitation = burst.astype(np.float32)
centre4 = np.argsort(np.linalg.norm(tx.element_centers[:, :2], axis=1))[:4]
events = []
for e in centre4:  # One cap fires, all listen (as in the multilens study).
    apod = np.zeros(tx.n_elements)
    apod[e] = 1.0
    events.append({"delays": np.zeros(tx.n_elements), "apodization": apod})
targets = np.array([[0.0, 0.0, z] for z in DEPTHS_MM])
rf, coords = Reception(tx, rx, fs=FS, c=C, verbose=False).sequence_rf(
    targets, np.ones(len(targets)), events
)
iq, coords_iq = RF2IQ(rf, coords, FC)  # The echoes do not depend on the beamformer.

# %% Beamform the same echoes three ways; lateral width and depth error at each target
x = np.arange(-6, 6.001, 0.05)
cuts, table = {}, []
for kind, element in probe.items():
    model = matrix(kind, element)
    for z_t in DEPTHS_MM:
        zs = np.arange(z_t - 2, z_t + 2.001, 0.05)
        X, Z = np.meshgrid(x, zs, indexing="ij")
        img = np.abs(DAS(iq, coords_iq, model, model, np.stack([X, 0 * X, Z], -1), events,
                         c=C, fnum=0.2, rx_apodization="rect")[0])  # fmt: skip
        ix, iz = np.unravel_index(np.argmax(img), img.shape)
        cut = img[:, iz] / img.max()
        above = x[cut >= 0.5]
        cuts[kind, z_t] = 20 * np.log10(cut)
        table.append((kind, z_t, above.max() - above.min(), zs[iz] - z_t, img.max()))
print(f"\n{'beamformed as':22s} {'depth':>5}  {'-6 dB width':>11}  {'depth error':>11}")
for kind, z_t, width, dz, _ in table:
    print(f"{kind:22s} {z_t:5.0f}  {width:9.2f} mm  {dz:+9.2f} mm")

# %% Plot: the cap and its two points, the phase each explains, the point spreads
fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))
ax = axes[0]
ax.plot(np.r_[-r[::-1], r], np.r_[z_face[::-1], z_face], "k", lw=2, label="cap face")
ax.plot(0, z_circle, "o", color="tab:orange", label=f"circle fit ({z_circle:+.2f} mm)")
ax.plot(0, z_phase, "s", color="tab:green", label=f"phase centre ({z_phase:+.2f} mm)")
ax.set(xlabel="r (mm)", ylabel="z (mm)", title="Cap profile (medium at z > 0)",
       aspect="equal", ylim=(-3.2, 0.8))  # fmt: skip
ax.legend(fontsize=8, loc="lower center")
ax = axes[1]
for (name, err), color in zip(errors.items(), ("tab:gray", "tab:orange", "tab:green")):
    ax.plot(np.degrees(angles), err, color=color, label=name)
ax.set(xlabel="Angle from the axis (deg)", ylabel="Phase error (deg)",
       title="Far-field phase left unexplained", ylim=(-200, 200))  # fmt: skip
ax.legend(fontsize=8)
for ax, z_t in zip(axes[2:], DEPTHS_MM):
    for kind, color in zip(probe, ("tab:gray", "tab:orange", "tab:green")):
        ax.plot(x, cuts[kind, z_t], color=color, label=kind)
    ax.axhline(-6, color="k", lw=0.6, ls=":")
    ax.set(xlabel="x (mm)", ylabel="Envelope (dB)", ylim=(-30, 1),
           title=f"Lateral cut at the target, z = {z_t:.0f} mm")  # fmt: skip
axes[2].legend(fontsize=8)
fig.suptitle("A dimpled lens cap: where its wave starts, and what that does to the image")
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to look at.** The circle fitted to the dimpled shape sits about 0.5 mm in front
# of the phase centre. Seen from the far field, the circle fit leaves a phase error that
# reaches about 100° at 55°, the phase centre about half of that. In the image, channels
# that see the target from wide angles then add in phase: at 20 mm the phase centre
# gives the narrowest spot (1.7 mm, against 1.9 mm for the circle fit and 2.9 mm for
# flat cells) and puts it at the right depth (the circle fit: 0.35 mm too shallow). At
# 35 mm this small 8×8 matrix sees the target only within about 20°, where the two
# points nearly agree, and so do the images; the full 252-cap matrix of the multilens
# study keeps the gain deeper. Flat cells at z = 0 are worst: they ignore the lens.
#
# **Try this.** Replace `profile` by a sphere, `lambda r: np.sqrt(3.2**2 - r**2) - 3.2`:
# the circle fit and the phase centre then nearly agree, and so do their images.
#
# **Where next.** Advanced study `04_multilens` uses these caps on the full 252-element
# matrix of the paper; `custom_surface_element.py` builds other round elements.
