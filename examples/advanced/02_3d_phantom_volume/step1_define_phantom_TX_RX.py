"""
Step 1 — define the scenario: probe (TX = RX), phantom, transmit sequence.

Everything steps 2-5 need is declared here once. Pick a scenario below (or set the
``SCENARIO`` environment variable):

    "vermon"  Vermon-type 32x32, 1024 channels, 3 MHz: the 4-D ultrafast research
              probe, ~0.8 mm PSF, minutes to run (start here).
    "zeus5"   ZeUS 55x55, 3025 channels, 5 MHz: pitch 0.97 lambda, ~0.3 mm PSF.
    "zeus10"  The same probe at 10 MHz: pitch 2 lambda, a coarse-pitch case (~8 h).

All three image the same seeded phantom, a "contrast ladder": an anechoic cyst at
mid-depth with a x4 tube below it, a second x4 tube, a x4 sphere offset to y = +2 mm
(absent at y = 0: proof the volume is 3-D), and three thin wires along y at three
depths, whose image width is the point spread function (PSF). Only two numbers change
with the probe: the scatterer count (set by the resolution cell) and the layout of the
virtual sources (set by the coverage rule below).

Transmit: diverging waves. Each one is delayed as if it came from a point BEHIND the
array (its virtual source), so one shot lights the whole volume; adding the images of
tilted sources synthesises a transmit focus everywhere. A diverging wave only lights the
cone through the aperture edges, so every source must see every corner of the volume.

Each probe sets an ``impulse_response`` (2-cycle burst at ``fc``): a real probe filters
the drive twice, ``e * h_tx * h_rx``. Without it the elements are ideally broadband, the
PSF grows by ~60 % and the sidelobes rise. The RF checkpoint of step 3 does NOT track the
impulse responses: if you change the pulse, delete the RF folder yourself.

Run with:
    uv run examples/advanced/02_3d_phantom_volume/step1_define_phantom_TX_RX.py
(prints the selected scenario; normally imported by steps 2 to 5).
"""

# %% Setup: pick the probe (SCENARIO).
import os
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).parents[1]))  # advanced/, for config.py.
from config import fig_folder

from esdiva.transducers import MatrixArrayTransducer

SCENARIO = os.environ.get("SCENARIO", "vermon")  # fast run first; zeus* take hours

# %% Medium and sampling (shared by all scenarios).
C = 1540.0  # speed of sound (m/s)
FS = 100e6  # simulation sampling rate (Hz)
PULSE_CYCLES = 2  # cycles of the Hann-windowed drive burst
DOWNSAMPLING = 2  # RF is stored at FS / 2 = 50 MHz, above Nyquist for every probe
SEED = 2026  # one seed: every script rebuilds the identical phantom

# One folder per scenario: RF from step 3, the beamformed IQ volume from step 4.
OUT_DIR = Path(__file__).parent / "out" / SCENARIO
RF_DIR = OUT_DIR / "RF"
IQ_DIR = OUT_DIR / "IQ"
FIG_DIR = fig_folder(__file__)  # figures named <scenario>_*.png


# %% Probes and pulse.
def excitation(fc: float):
    """Hann-windowed 2-cycle drive burst at ``fc`` (float32, sampled at FS)."""
    t = np.arange(0, PULSE_CYCLES / fc, 1.0 / FS)
    return (np.sin(2 * np.pi * fc * t) * np.hanning(t.size)).astype(np.float32)


def matrix_probe(n_side, element_mm, kerf_mm, fc):
    """A square n_side x n_side matrix, one patch per element, with its impulse response.
    One patch is enough: a ~0.3 mm face is far inside the far-field limit."""
    probe = MatrixArrayTransducer(
        n_elements_x=n_side,
        n_elements_y=n_side,
        element_width_mm=element_mm,
        element_height_mm=element_mm,
        kerf_x_mm=kerf_mm,
        kerf_y_mm=kerf_mm,
        no_sub_x=1,
        no_sub_y=1,
        frequency_Hz=fc,
    )
    probe.impulse_response = excitation(fc)
    return probe


def make_zeus(fc: float = 5e6):
    """ZeUS: 55x55 elements, 0.29 mm square, 0.30 mm pitch (16.49 mm aperture)."""
    return matrix_probe(55, 0.29, 0.01, fc)


def make_vermon(fc: float = 3e6):
    """Vermon-type 32x32, 0.30 mm pitch (Provost et al., Phys. Med. Biol. 2014).
    The real probe has three dead rows; they are modelled as working."""
    return matrix_probe(32, 0.275, 0.025, fc)


# %% Phantom: the contrast ladder.
def resolution_cell_mm3(z_mm: float, fc: float, aperture_mm: float) -> float:
    """Resolution-cell volume at depth ``z_mm``: (lambda z / D)^2 laterally, half the
    pulse length axially. Fully developed speckle needs ~5-10 scatterers per cell."""
    lam = C / fc * 1e3
    lateral = lam * z_mm / aperture_mm
    axial = PULSE_CYCLES * lam / 2.0
    return lateral * lateral * axial


def phantom_map(box_mm, shape, tubes, spheres):
    """Echogenicity map (Nx, Ny, Nz): background 1, then tubes along y, then spheres.

    A tube is ``((cx, cz), radius_mm, gain)``, the same circle at every y (a vessel
    crossing the image plane); a sphere is ``((cx, cy, cz), radius_mm, gain)``.
    Gain 0 is anechoic, above 1 hyperechoic."""
    axes = [np.linspace(*box_mm[f"{ax}_extent"], n) for ax, n in zip("xyz", shape)]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    emap = np.ones(shape)
    for (cx, cz), r, gain in tubes:
        emap[(X - cx) ** 2 + (Z - cz) ** 2 < r**2] = gain
    for (cx, cy, cz), r, gain in spheres:
        emap[(X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz) ** 2 < r**2] = gain
    return emap


def build_phantom(sc: dict):
    """Scatterer positions (mm) and amplitudes of a scenario. Seeded.

    Speckle: random scatterers, ``sc["per_cell"]`` per resolution cell, amplitude
    N(0, 1) x echogenicity. Wires: lines of scatterers along y, spaced below lambda / 2
    so they echo as one continuous target; amplitude 4 (+10 dB over speckle) is bright
    enough to read and keeps their sidelobes under the speckle."""
    from esdiva.utilities import make_phantom

    vol = sc["volume"]
    vol_mm3 = np.prod([np.diff(vol[f"{ax}_extent"])[0] for ax in "xyz"])
    z_mid = float(np.mean(vol["z_extent"]))
    cell = resolution_cell_mm3(z_mid, sc["fc"], sc["aperture_mm"])
    n_scat = int(sc["per_cell"] * vol_mm3 / cell)
    emap = phantom_map(vol, (96, 96, 64), sc["tubes"], sc["spheres"])
    pos, amp = make_phantom(vol, n_scat, echogenicity_map=emap, seed=SEED)
    ys = np.arange(*vol["y_extent"], sc["wire_dy"])
    wires = np.array([[sc["wire_x"], y, z] for z in sc["wire_z"] for y in ys])
    pos = np.vstack([pos, wires])
    amp = np.concatenate([amp, np.full(len(wires), sc["wire_amp"])])
    return pos, amp


def lateral_psf_mm(sc: dict) -> float:
    """Lateral PSF width lambda z / D at the depth of the target tier (mm)."""
    return C / sc["fc"] * 1e3 * sc["tier_z"] / sc["aperture_mm"]


def depth_gain(iq, x_mm, sc: dict):
    """Time-gain compensation: one gain per depth, 1 / (smoothed lateral MEDIAN envelope).

    A gain that depends on depth only cannot create lateral contrast; it levels the
    depth ramp so one display window fits the volume. The wire columns are left out
    (they span the whole elevation and would bias the median at their depths); the
    tubes need no mask, the median ignores them."""
    away_from_wire = np.abs(x_mm - sc["wire_x"]) > max(0.5, 1.5 * lateral_psf_mm(sc))
    profile = np.median(np.abs(iq[away_from_wire]), axis=(0, 1))
    profile = gaussian_filter1d(profile, sigma=2.0 / sc["grid"]["dz"])  # 2 mm
    return profile.max() / profile.clip(min=profile.max() * 1e-3)


# %% Transmit sequence: diverging waves.
def dw_events(transducer, virtual_sources_mm):
    """One diverging-wave event per virtual source.

    Element e fires at its extra path from the source, so the wavefront is a sphere
    centred on it: delay_e = (|r_e - r_vs| - min |r_e - r_vs|) / c. Each event also
    carries ``virtual_source_mm`` for the beamformer (`das_volume`); step 3 strips it
    before simulating, since `sequence_rf` reads only delays and apodization."""
    centers = transducer.element_centers  # (E, 3), metres
    events = []
    for vs in np.atleast_2d(np.asarray(virtual_sources_mm, dtype=float)):
        d = np.linalg.norm(centers - vs * 1e-3, axis=1) / C
        events.append(
            {
                "delays": (d - d.min()).astype(np.float32),
                "apodization": np.ones(centers.shape[0], np.float32),
                "virtual_source_mm": np.asarray(vs, dtype=float),
            }
        )
    return events


def virtual_sources(z_mm, rings):
    """Sources at depth ``z_mm`` (< 0: behind the probe): one on axis, then rings
    ``(radius_mm, count, start_angle_deg)``. Turning each ring against the previous
    one spreads the transmit tilts evenly over the aperture."""
    vs = [[0.0, 0.0, z_mm]]
    for r, n, az0 in rings:
        for a in az0 + np.arange(n) * (360.0 / n):
            vs.append([r * np.cos(np.deg2rad(a)), r * np.sin(np.deg2rad(a)), z_mm])
    return np.array(vs)


# The first 9 sources (axis + an 8-source ring) are tilted by the same 5.7 deg on every
# probe, so ``vs_mm[:9]`` compares probes like for like; extra rings add wider tilts.
BASE_TILT_DEG = float(np.degrees(np.arctan(4.0 / 40.0)))  # 5.71 deg, from zeus10


def base_ring_plus(z_mm, extra_rings=()):
    """Axis source, the shared 8-source ring at BASE_TILT_DEG, then ``extra_rings``."""
    r0 = abs(z_mm) * np.tan(np.deg2rad(BASE_TILT_DEG))
    return virtual_sources(z_mm, [(r0, 8, 0.0), *extra_rings])


# %% Scenarios. All coordinates in mm.
# The same phantom for every probe: cyst r = 2 at the z = 15 mid-depth, a x4 tube below
# it and a second x4 tube at x = 3.2, a x4 sphere at y = +2, wires at z = 11, 15, 19.
_PHANTOM = {
    "volume": {
        "x_extent": [-5.5, 5.5],
        "y_extent": [-3.5, 3.5],
        "z_extent": [10.0, 20.0],
    },
    "tubes": [
        ((-2.8, 15.0), 2.0, 0.0),  # anechoic cyst
        ((3.2, 15.0), 1.0, 4.0),  # x4 tube
        ((-2.8, 18.5), 1.0, 4.0),  # x4 tube under the cyst
    ],
    "spheres": [((-2.8, 2.0, 11.5), 0.8, 4.0)],
    "wire_x": 0.5,
    "wire_z": np.array([11.0, 15.0, 19.0]),
    "wire_amp": 4.0,
    "tier_z": 15.0,  # depth of the target tier, where metrics and C-planes are read
    "slice_y": 2.0,  # elevation slice through the sphere
    "grid": {
        "x_extent": [-5.2, 5.2],
        "y_extent": [-3.2, 3.2],
        "z_extent": [10.3, 19.7],
        "dx": 0.1,
        "dy": 0.1,
        "dz": 0.05,
    },
    "aperture_mm": 55 * 0.30 - 0.01,  # 16.49, the ZeUS
}

SCENARIOS = {
    # 5 MHz: pitch 0.97 lambda, so no grating lobes; 21 close sources (up to 16.7 deg).
    "zeus5": {
        **_PHANTOM,
        "fc": 5e6,
        "make_probe": make_zeus,
        "per_cell": 10,
        "checkpoint_chunks": 2,
        "wire_dy": 0.1,  # < lambda / 2 = 0.154 mm
        "vs_mm": base_ring_plus(-20.0, [(4.0, 8, 0.0), (6.0, 4, 22.5)]),
    },
    # 10 MHz: pitch 2 lambda, the coarse-pitch case; 9 far sources (~1.3 M scatterers).
    "zeus10": {
        **_PHANTOM,
        "fc": 10e6,
        "make_probe": make_zeus,
        "per_cell": 5,
        "checkpoint_chunks": 4,
        "wire_dy": 0.05,  # < lambda / 2 = 0.077 mm
        "vs_mm": base_ring_plus(-40.0),
    },
    # 3 MHz, 9.6 mm aperture: ~0.8 mm PSF, so the cyst is still ~2.5 PSF wide.
    # Coverage rule: a source at (r, -z_s) lights the cone through the aperture edges;
    # to reach the far corner (x = 5.5, z = 20) with a 4.8 mm half-aperture,
    # 4.8 + (4.8 - r) 20 / z_s >= 5.5, so r <= 4.45 mm at z_s = 10 mm.
    "vermon": {
        **_PHANTOM,
        "fc": 3e6,
        "make_probe": make_vermon,
        "per_cell": 10,
        "checkpoint_chunks": 1,
        "wire_dy": 0.15,  # < lambda / 2 = 0.257 mm
        "aperture_mm": 32 * 0.30 - 0.025,  # 9.575
        "vs_mm": base_ring_plus(-10.0, [(2.5, 8, 0.0), (4.4, 8, 11.25)]),
    },
}

if SCENARIO not in SCENARIOS:
    raise ValueError(f"unknown scenario {SCENARIO!r}; pick one of {list(SCENARIOS)}")
SC = SCENARIOS[SCENARIO]

# %% Print the chosen scenario.
if __name__ == "__main__":
    print(f"Scenario '{SCENARIO}':")
    print(f"  probe      {SC['make_probe'].__name__}, fc = {SC['fc'] / 1e6:.0f} MHz")
    n_vs, z_vs = len(SC["vs_mm"]), SC["vs_mm"][0, 2]
    print(f"  sequence   {n_vs} diverging waves, z_vs = {z_vs:.0f} mm")
    pos, amp = build_phantom(SC)
    print(f"  phantom    {pos.shape[0]:,d} scatterers ({SC['per_cell']}/cell)")
