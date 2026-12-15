"""
Step 1 — the probe and the three linear pulses of a cross-amplitude-modulation (xAM) X-wave.

Nonlinear sound-sheet microscopy (Heiles et al., Science 2025) images microbubbles
and gas vesicles in a thin "sound sheet" swept through a volume by a row-column
addressed (RCA) probe. Its transmit sequence is built only from linear pressure
fields and arithmetic on them, which is exactly what `Field` does:

1. The RCA probe of Learn 12 (`RowColumnAddressedTransducer`): N column bars crossed
   with N row bars, 2N channels instead of N². Here the columns fire.
2. A sub-aperture is split in two halves that emit plane waves (Learn 04) tilted toward
   each other at +alpha and -alpha (an "X-wave"). They cross along the bisector plane.
3. xAM fires three pulses: TX1 both halves, TX2 the left half only, TX3 the right
   half only. Tissue scatters linearly, so its echoes obey TX1 - TX2 - TX3 = 0 and
   cancel. A bubble's echo also grows with the square of the local pressure, so
   (p_L + p_R)² - p_L² - p_R² = 2·p_L·p_R survives — and only where both plane-wave
   pulses are present at the same instant: a thin sheet around the bisector.

eSDIva simulates the three linear pressure fields. The quadratic step is a model of
the bubble response (the leading nonlinear term), applied point by point with
`Field` arithmetic — no nonlinear propagation is simulated.

Probe and sequence follow the paper's order of magnitude (pitch ≈ lambda at
15.6 MHz, 2-cycle bursts, alpha ≈ 20°); the sub-aperture size is chosen for a
quick run. Steps 2 and 3 import the probe and `three_pulses` from here.

Run with:
    uv run examples/advanced/01_rca_xam_sound_sheet/step1_xam_sequence.py
"""

# %% The row-column probe (Learn 12) and the field plane.
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))  # advanced/, for config.py.
from config import SAVE_FIG, SCALE, fig_folder  # noqa: E402, F401

from esdiva import Emission, Field  # noqa: E402
from esdiva.transducers import RowColumnAddressedTransducer  # noqa: E402
from esdiva.utilities import tone_burst  # noqa: E402

FIG_FOLDER = fig_folder(__file__)  # expected/ or out/ next to this script.

C, FC, FS = 1540.0, 15.6e6, 100e6
ALPHA_DEG = 20.0
N_HALF = 26  # elements per half-aperture
SHIFT = 8  # offset of the sub-aperture from the array centre, in elements

rca = RowColumnAddressedTransducer(
    n_elements=64,
    element_width_mm=0.09,
    kerf_mm=0.01,  # pitch 0.1 mm ≈ lambda (0.099 mm)
    no_sub_x=1,
    no_sub_y=32,  # 6.4 mm bars cut into 0.2 mm patches (far field from ~1 mm)
    frequency_Hz=FC,
)
cols = rca.columns
x_el = cols.element_centers[:, 0]
burst = tone_burst(FC, n_cycles=2, fs=FS)

# XZ plane through the bar centres (y = 0). dx = 0.02 mm resolves a ~0.1 mm sheet
# and makes the slid aperture (8 x 0.1 mm) an exact number of grid steps.
grid = {
    "x_extent": [-2, 2],
    "y_extent": [0, 0],
    "z_extent": [0.5, 8],
    "dx": 0.02,
    "dy": 0,
    "dz": 0.05,
}


# %% The X-wave: two half-apertures tilted toward each other (plane waves, Learn 04).
def xwave(first):
    """Delays and half-aperture masks of an X-wave from elements first..first+2N-1.

    Each half is a plane wave tilted toward the bisector (delay ∝ the element's
    projection on the propagation direction, x·sin(±alpha)/c). The halves are
    mirror images, so their wavefronts meet ON the bisector together.
    """
    left = np.zeros(cols.n_elements, bool)
    right = np.zeros(cols.n_elements, bool)
    left[first : first + N_HALF] = True
    right[first + N_HALF : first + 2 * N_HALF] = True
    s = np.sin(np.deg2rad(ALPHA_DEG))
    delays = np.zeros(cols.n_elements)
    delays[left] = x_el[left] * s / C  # left half steers toward +x
    delays[right] = -x_el[right] * s / C  # right half steers toward -x
    delays[left] -= delays[left].min()
    delays[right] -= delays[right].min()
    return delays, left, right


def emit(delays, mask, plane=grid):
    """Signed transient pressure of the elements in ``mask`` as a `Field`.

    Delays are the same for every pulse of one X-wave and only the apodization
    changes, so all pulses share one time axis and subtract sample by sample.
    """
    cols.delays = delays
    cols.apodization = mask.astype(float)
    p, coords = Emission(cols, fs=FS, c=C, excitation=burst, verbose=False)(plane)
    return Field(p, coords)


# The X-wave used by every step, its sub-aperture slid SHIFT elements off centre.
first = (cols.n_elements - 2 * N_HALF) // 2 - SHIFT // 2
delays, left, right = xwave(first)
x_mid = 0.5 * (x_el[first + N_HALF - 1] + x_el[first + N_HALF]) * 1e3  # bisector, mm


def three_pulses(plane=grid):
    """TX1 (both halves), TX2 (left), TX3 (right) on ``plane``, one time axis."""
    return [emit(delays, m, plane) for m in (left | right, left, right)]


def xam_rms(tx1, tx2, tx3):
    """Time-RMS of the bubble (non-linear) echo TX1^2 - TX2^2 - TX3^2 = 2 p_L p_R.
    A `Field` on the same grid, the time axis averaged out."""
    return np.sqrt(((tx1**2 - tx2**2 - tx3**2) ** 2).mean(axis=0))


# %% Fire the three pulses, check the linear echo cancels, make the movie.
if __name__ == "__main__":
    import imageio_ffmpeg
    import matplotlib.pyplot as plt
    from helpers import animate_xam

    tx1, tx2, tx3 = three_pulses()
    assert tx1.coords["t0"] == tx2.coords["t0"] == tx3.coords["t0"]
    linear_residual = tx1 - tx2 - tx3  # linear echo: cancels by superposition
    res = np.abs(linear_residual.data).max() / np.abs(tx1.data).max()
    print(f"linear residual TX1-TX2-TX3: {res:.1e} of peak (float32 round-off)")

    # Movie of the sequence: the three pulses and both xAM combinations in time.
    video = FIG_FOLDER / "step1_xam_sequence.mp4" if SAVE_FIG else None
    if SAVE_FIG:
        FIG_FOLDER.mkdir(parents=True, exist_ok=True)
    movie = animate_xam(tx1, tx2, tx3, video)
    if SAVE_FIG:  # Same movie as a GIF; one palette for all frames keeps it small.
        ffmpeg, gif = imageio_ffmpeg.get_ffmpeg_exe(), video.with_suffix(".gif")
        palette = "split[a][b];[a]palettegen[p];[b][p]paletteuse"
        subprocess.run([ffmpeg, "-v", "error", "-y", "-i", video, "-vf", palette, gif])
    else:
        plt.show()
