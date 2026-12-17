<h1 align="center">🌊 eSDIva</h1>
<p align="center"><b>Efficient Sparse Delta Integration for Vectorized Acoustics.</b></p>
<p align="center">
Build any ultrasound probe in a few lines, then see the sound it sends and hear the echoes it gets back.
</p>

[![PyPI version](https://img.shields.io/pypi/v/esdiva)](https://pypi.org/project/esdiva/)
[![Python versions](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)](https://pypi.org/project/esdiva/)
[![DOI](https://img.shields.io/badge/DOI-10.48550%2FarXiv.2608.26891-b31b1b)](https://doi.org/10.48550/arXiv.2608.26891)
[![codecov](https://codecov.io/gh/EstebanRivera08/eSDIva/graph/badge.svg)](https://codecov.io/gh/EstebanRivera08/eSDIva)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://estebanrivera08.github.io/eSDIva/)

📖 **Documentation:** <https://estebanrivera08.github.io/eSDIva/>
🎓 **New here?** Jump to the [Learn by example](#learn-by-example) lessons — run them in your browser, no install.

## What is eSDIva?

eSDIva is an open-source ultrasound simulator written in Python for research 
and academy. You describe a transducer (a linear array, a matrix probe, a curved lens, or
a shape of your own), and eSDIva computes the pressure field it emits or the
radio-frequency (RF) echoes it receives from a phantom. No MATLAB licence or compiled
toolbox is needed: `pip install` and you are ready.

Under the hood it uses the spatial impulse response (SIR) of Tupholme and Stepanishen,
under the same assumptions as the classic Field II simulator: linear acoustics in a
homogeneous medium, point scatterers, and an aperture cut into small rectangular
patches whose contributions add up. If you have used Field II, the workflow will feel
familiar (build a transducer, set focus and apodization, compute a field or a scattered
RF), with Python objects instead of global state and a few more modern options.
eSDIva computes the SIR in three ways that give the same answer:

- **FST** (Fully Sampled Trapezoid), the classic Field II approach;
- **SDI** (Sparse Delta Integration), a new method that gets the same SIR much faster;
- **spectral**, a closed-form expression exact at every frequency, with no time sampling.

You rarely need to choose: eSDIva picks the fastest one for each run. Excitation pulse,
impulse responses, attenuation and baffle are then applied the same way in emission and
reception, so the two always mirror each other.

The code is written to be read. Each function explains the acoustics it computes, so
you can check a result, learn from it, or adapt it to your own study.

> [!NOTE]
> **Status:** eSDIva is approaching a stable release, and its physics is covered by
> automated tests. A few names may still change when we find a friendlier way to use
> them. Questions, ideas or problems are very welcome in the
> [issues](https://github.com/EstebanRivera08/eSDIva/issues).
>
> eSDIva accompanies the paper [arXiv:2608.26891](https://arxiv.org/abs/2608.26891).
> It aims to give researchers building blocks they can inspect, reuse and extend
> with the rest of the scientific Python ecosystem.

## What you can do

eSDIva follows the chain of an ultrasound experiment: define the probe, transmit,
record the echoes, form an image. Every result is a NumPy array with its coordinates.

- **Model the transducer.** Linear, convex, matrix and row-column arrays, pistons,
  curved lenses, custom layouts, or a Field II import. Each element is a set of small
  rectangular patches; focusing delays and apodization take one call each.
- **Compute the transmitted field** (`Emission`). *Monochromatic*: the beam pattern at
  the centre frequency (focus, side and grating lobes). *Transient*: the signed
  pressure in pascals as the pulse travels. One shared drive or one per element.
- **Simulate the echoes** (`Reception`). Pulse-echo RF channel data from point
  scatterers (linear Born model): PSFs, speckle phantoms, moving scatterers for
  Doppler. Focused lines, plane and diverging waves, full matrix capture. Long runs
  checkpoint to disk and resume.
- **Form images.** The standard pipeline: RF → IQ (`RF2IQ`) → one delay-and-sum
  beamformer (`DAS`) for every probe and transmit (focused, plane, diverging, row-column),
  then envelope or Doppler (SVD clutter filter, Kasai). Or HDF5 export (UFF field names)
  for MATLAB, USTB or your own code.
- **Describe the medium and hardware.** Power-law attenuation with causal dispersion,
  rigid or soft baffle, transducer impulse responses
  ([attenuation guide](https://estebanrivera08.github.io/eSDIva/user-guide/attenuation/)).
  The medium is linear and homogeneous.
- **Visualise.** Matplotlib slices, PyVista 3-D scenes and movies, STL overlays, and
  BrainGlobe atlas registration for neuro-ultrasound targeting.
- **Work with an AI assistant.** Ready-made skills (`skills/`) for Claude Code, OpenAI
  Codex or OpenCode
  ([AI assistant guide](https://estebanrivera08.github.io/eSDIva/user-guide/ai-assistant/)).

## Gallery

<table>
<tr>
<td width="50%"><img src="docs/user-guide/assets/matrix_array_field.png" width="100%" alt="Focused pressure field"><br><sub><b>Focused monochromatic field</b> — matrix array</sub></td>
<td width="50%"><img src="docs/user-guide/assets/matrix_pw_3d.gif" width="100%" alt="Steered plane-wave transient"><br><sub><b>Steered plane wave</b> — 3-D transient</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/user-guide/assets/rat_brain_zones.png" width="100%" alt="Atlas-registered targeting"><br><sub><b>Atlas-registered targeting</b> — rat brain, free-field beam (no skull in the acoustic model)</sub></td>
<td width="50%"><img src="docs/user-guide/assets/stl_simulation.png" width="100%" alt="STL mesh overlaid on a 3-D field"><br><sub><b>STL mesh overlay</b> — drop any `.stl` component into the 3-D render</sub></td>
</tr>
<tr>
<td width="50%"><img src="examples/advanced/02_3d_phantom_volume/expected/vermon_phantom_setup.png" width="100%" alt="Matrix probe, virtual sources and phantom"><br><sub><b>Phantom design</b> — matrix probe, diverging-wave sources and scatterer cloud, before the run</sub></td>
<td width="50%"><img src="examples/advanced/02_3d_phantom_volume/expected/vermon_volume_3d.png" width="100%" alt="3-D B-mode volume"><br><sub><b>Simulated phantom</b> — 3-D B-mode volume, 32×32 matrix (3 MHz), fast RF + DAS</sub></td>
</tr>
<tr>
<td width="50%"><img src="examples/advanced/04_multilens/expected/step1_element_fit_optimization.gif" width="100%" alt="Radial-profile optimization"><br><sub><b>Radial-profile optimization</b> — fit a curved cap to a target directivity</sub></td>
<td width="50%"><img src="examples/advanced/04_multilens/expected/step2_matrix_psf_probe.png" width="100%" alt="Multilens matrix point PSF"><br><sub><b>Multilens matrix PSF</b> — optimized caps, beamformed from each element's virtual centre</sub></td>
</tr>
<tr>
<td width="50%"><img src="examples/advanced/01_rca_xam_sound_sheet/expected/step1_xam_sequence.gif" width="100%" alt="xAM sequence in time"><br><sub><b>Modelling non-linearity with linear simulations</b> — xAM sound sheet from three linear pulses</sub></td>
<td width="50%"><img src="examples/advanced/01_rca_xam_sound_sheet/expected/step3_sheet_in_3d.png" width="100%" alt="RCA probe with its xAM sheets"><br><sub><b>RCA probe integration</b> — row-column probe with its simulated XZ and YZ xAM sheets</sub></td>
</tr>
<tr>
<td width="50%"><img src="examples/learn/expected/12_rca_psf_2.png" width="100%" alt="3-D PSF of a row-column probe"><br><sub><b>3-D point spread</b> — row-column probe, each half and their sum (Learn 12)</sub></td>
<td width="50%"><img src="examples/learn/expected/11_doppler_kasai_2.png" width="100%" alt="Doppler with Kasai"><br><sub><b>Doppler</b> — velocity from the phase of beamformed IQ (Learn 11)</sub></td>
</tr>
<tr>
<td colspan="2" align="center"><a href="examples/advanced/05_vector_flow_spiral/expected/step7_vector_flow.mp4"><img src="examples/advanced/05_vector_flow_spiral/expected/step7_vector_flow.gif" width="80%" alt="3-D vector flow movie"></a><br><sub><b>3-D vector flow</b> — spiral multilens probe, Hadamard-coded caps, Doppler projections fitted into velocity vectors (click for the full movie)</sub></td>
</tr>
</table>

---

## Installation

### 1. Set up a virtual environment

We recommend installing eSDIva in a virtual environment to avoid dependency conflicts with other Python packages. Using [uv](https://docs.astral.sh/uv/guides/install-python/), you can create a new project folder with a virtual environment as follows:

```bash
uv init new_project
```

If you already have a project folder, create a virtual environment with:

```bash
uv venv
```

### 2. Install eSDIva

From PyPI, with everything switched on:

```bash
uv add "esdiva[all]"          # or:  pip install "esdiva[all]"
```

If you installed with `uv`, you can also run the bundled demo for fun:

```bash
uv run esdiva                 # simulates and renders a focused 3-D field
```

For the latest development version from GitHub:

```bash
uv add "esdiva[all] @ git+https://github.com/EstebanRivera08/eSDIva.git"
```

#### Slimming the install

`[all]` is the recommended install and pulls every feature. If you don't need
some of them — on a headless cluster, in CI, or inside a container — install
plain `esdiva` and add back only the extras you use:

| Install | What you get |
| --- | --- |
| `esdiva` | The simulator core: fields, transducers, reception, beamforming, 2-D and 3-D plotting. Enough for everything in the Quick Start. |
| `esdiva[atlas]` | `utilities.BG_Atlas`, which maps computed fields onto brain anatomy through [BrainGlobe](https://brainglobe.info/). Adds pandas, pyarrow and tifffile. |
| `esdiva[video]` | Saving animations as `.mp4`/`.avi`/`.gif` from the plotting utilities. Adds imageio and a bundled ffmpeg. Without it, static plots and screenshots still work. |
| `esdiva[jupyter]` | Interactive 3-D PyVista scenes rendered *inside* a notebook. Adds the trame and ipywidgets stack. Without it, 3-D still opens in a desktop window. |
| `esdiva[all]` | All of the above. |

Extras combine: `pip install "esdiva[atlas,video]"`. Using a feature whose extra
is missing raises an error naming the extra to install, so nothing fails
silently.

### 3. Check installation

Check that eSDIva is correctly installed by opening a Python interpreter and
importing the package:

```python
import esdiva
```

If no error is raised, you have installed eSDIva correctly.

---

## Quick Start

```python
import esdiva as diva

# Define transducer (mm units; no_sub_x/no_sub_y are keyword-only)
tx = diva.transducers.LinearArrayTransducer(
    n_elements=64,
    element_width_mm=0.25,
    element_height_mm=12.0,
    kerf_mm=0.05,
    no_sub_x=2,
    no_sub_y=4,
    frequency_Hz=5e6,
)
tx.compute_delays(focus_mm=[0, 0, 30])
tx.compute_apodization(focus_mm=[0, 0, 30], FoverD=2.0)

# Define field grid
field_points = {
    "x_extent": [-5, 5],
    "y_extent": [-0.5, 0.5],
    "z_extent": [5, 55],
    "dx": 0.1,
    "dy": 1.0,
    "dz": 0.2,
}

# Run a monochromatic simulation → pressure amplitude at fc
sim = diva.Emission(tx, monochromatic=True)
p, coords = sim(field_points)

# Visualize
diva.plot2D_pressure_slices(p, coords=coords, db_scale=True, vmin=-40)
```

### Two SIR kernels: temporal and spectral

You can skip this section: by default eSDIva picks the fastest kernel for you. If you want to pin one, both simulators take `method=`. The physics is the same (the trapezoidal SIR of each patch) and the two agree to about 1 %; only the route differs:

| `method` | SIR | Best for |
| --- | --- | --- |
| `"spectral"` | closed‑form `H(r, ω)`, evaluated only at the frequencies the pulse occupies | monochromatic fields, per‑element drives or attenuation, and **all reception** |
| `"temporal"` (= `"sdi"`), `"fst"`, `"auto"` | sampled `h(r, t)`, then an FFT | single‑group transient emission fields on dense grids |

```python
p, coords = diva.Emission(tx, excitation=pulse)(field_points)          # method=None: fastest for the mode
rf, coords = diva.Reception(tx, rx, excitation=pulse).pulse_echo_rf(pos_mm, amp)  # method=None: fastest per run
p_t, _ = diva.Emission(tx, excitation=pulse, method="temporal")(field_points)     # pin a kernel
```

`Emission(method=None)` and `Reception(method=None)` both pick the kernel measured fastest per run: for reception, temporal for a lossless single-drive summed RF, spectral when a frequency transfer function is unavoidable (attenuation, per-element drive, or the per-scatterer PSF).

---

## Learn by example

The fastest way in: 15 short lessons, one physical idea each, in order. Each is a
plain Python script **and** a Jupyter notebook. Nothing installed yet? Click
**Open in Colab** to run it in your browser.

| # | Lesson | You learn | Notebook | Online |
|---|--------|-----------|----------|--------|
| 01 | [Transducers](examples/learn/01_transducers.py) | an aperture is a set of small patches; delays and apodization | [notebook](examples/learn/notebooks/01_transducers.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/01_transducers.ipynb) |
| 02 | [Piston & bowl](examples/learn/02_piston_and_bowl_cw.py) | near field, far field, geometric focusing | [notebook](examples/learn/notebooks/02_piston_and_bowl_cw.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/02_piston_and_bowl_cw.ipynb) |
| 03 | [Array focusing](examples/learn/03_array_focusing_cw.py) | focal width ≈ λ·F/D | [notebook](examples/learn/notebooks/03_array_focusing_cw.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/03_array_focusing_cw.ipynb) |
| 04 | [Plane vs diverging wave](examples/learn/04_plane_vs_diverging_wave.py) | the delay law shapes the wavefront | [notebook](examples/learn/notebooks/04_plane_vs_diverging_wave.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/04_plane_vs_diverging_wave.ipynb) |
| 05 | [Pulse-echo RF](examples/learn/05_pulse_echo_rf.py) | channel data: one hyperbola per scatterer | [notebook](examples/learn/notebooks/05_pulse_echo_rf.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/05_pulse_echo_rf.ipynb) |
| 06 | [RF to IQ](examples/learn/06_rf_to_iq.py) | IQ demodulation: envelope and phase; why Hilbert works | [notebook](examples/learn/notebooks/06_rf_to_iq.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/06_rf_to_iq.ipynb) |
| 07 | [PSF of a single element](examples/learn/07_psf_monoelement.py) | PSF of one focused element: move the point, not the probe | [notebook](examples/learn/notebooks/07_psf_monoelement.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/07_psf_monoelement.ipynb) |
| 08 | [PSF of an array: focused lines](examples/learn/08_psf_multielement.py) | focused lines: the array focuses, no DAS needed | [notebook](examples/learn/notebooks/08_psf_multielement.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/08_psf_multielement.ipynb) |
| 09 | [Ultrafast imaging and delay-and-sum](examples/learn/09_ultrafast_das.py) | store the channel data, rebuild the image with DAS | [notebook](examples/learn/notebooks/09_ultrafast_das.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/09_ultrafast_das.ipynb) |
| 10 | [Speckle phantom](examples/learn/10_speckle_phantom.py) | conventional vs ultrafast; coherent vs incoherent compounding | [notebook](examples/learn/notebooks/10_speckle_phantom.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/10_speckle_phantom.ipynb) |
| 11 | [Doppler (Kasai)](examples/learn/11_doppler_kasai.py) | velocity from the slow-time phase of beamformed IQ; aliasing; power Doppler | [notebook](examples/learn/notebooks/11_doppler_kasai.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/11_doppler_kasai.ipynb) |
| 12 | [RCA probe PSF](examples/learn/12_rca_psf.py) | 3-D PSF from 2·N wires: receive focus in y, compounding in x | [notebook](examples/learn/notebooks/12_rca_psf.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/12_rca_psf.ipynb) |
| 13 | [Full matrix capture](examples/learn/13_full_matrix_capture.py) | N × N signals, reciprocity | [notebook](examples/learn/notebooks/13_full_matrix_capture.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/13_full_matrix_capture.ipynb) |
| 14 | [Attenuation](examples/learn/14_attenuation.py) | α·f^y loss with depth | [notebook](examples/learn/notebooks/14_attenuation.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/14_attenuation.ipynb) |
| 15 | [Why SDI, and Python for your project](examples/learn/15_why_sdi_python.py) | the SDI trick, and a recap of the Python used | [notebook](examples/learn/notebooks/15_why_sdi_python.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/15_why_sdi_python.ipynb) |

Run a script from a clone of this repo: `uv run examples/learn/01_transducers.py`.
New to notebooks (kernels, cells, Colab)? See
[Scripts or notebooks?](https://estebanrivera08.github.io/eSDIva/examples/#notebooks).

---

## Citing eSDIva

If you use eSDIva in your research, please cite it using the following reference:

```bibtex
@misc{rivera2026sparsedeltaintegrationmethod,
      title={Sparse Delta Integration method for the calculation of spatiotemporal pressure fields of arbitrary ultrasound transducer geometries}, 
      author={Deyver E. Rivera and Charlie Demene and Mickael Tanter},
      year={2026},
      eprint={2608.26891},
      archivePrefix={arXiv},
      primaryClass={physics.med-ph},
      url={https://arxiv.org/abs/2608.26891}, 
}
```


## References

These works underpin the theory and helped as inspiration for the methods implemented in eSDIva (far-field trapezoid SIR for rectangular apertures, pulse‑echo modelling, power‑law attenuation, beamforming and Doppler, and related simulators).

1. B. T. Cox, S. Kara, S. R. Arridge, and P. C. Beard, "k‑space propagation models for acoustically heterogeneous media: Application to biomedical photoacoustics," *The Journal of the Acoustical Society of America*, vol. 121, no. 6, pp. 3453–3464, Jun. 2007. [Online]. Available: <https://pubs.aip.org/jasa/article/121/6/3453/537252/>
2. G. Pinton, J. Dahl, S. Rosenzweig, and G. Trahey, "A heterogeneous nonlinear attenuating full‑wave model of ultrasound," *IEEE Trans. Ultrason., Ferroelect., Freq. Contr.*, vol. 56, no. 3, pp. 474–488, Mar. 2009. [Online]. Available: <http://ieeexplore.ieee.org/document/4816057/>
3. E. Bossy, M. Talmant, and P. Laugier, "Three‑dimensional simulations of ultrasonic axial transmission velocity measurement on cortical bone models," *The Journal of the Acoustical Society of America*, vol. 115, no. 5, pp. 2314–2324, May 2004. [Online]. Available: <https://pubs.aip.org/jasa/article/115/5/2314/546299/>
4. B. E. Treeby and B. T. Cox, "k‑Wave: MATLAB toolbox for the simulation and reconstruction of photoacoustic wave fields," *J. Biomed. Opt.*, vol. 15, no. 2, p. 021314, 2010. [Online]. Available: <http://biomedicaloptics.spiedigitallibrary.org/article.aspx?doi=10.1117/1.3360308>
5. J. A. Jensen, "FIELD: A program for simulating ultrasound systems," *Medical & Biological Engineering & Computing*, vol. 34, no. Supplement 1, Part 1, pp. 351–352, Jan. 1996.
6. G. E. Tupholme, "Generation of acoustic pulses by baffled plane pistons," *Mathematika*, vol. 16, no. 2, pp. 209–224, Dec. 1969. [Online]. Available: <https://onlinelibrary.wiley.com/doi/abs/10.1112/S0025579300008184>
7. P. R. Stepanishen, "Transient Radiation from Pistons in an Infinite Planar Baffle," *Journal of the Acoustical Society of America*, vol. 49, pp. 1629–1638, Mar. 1971. [Online]. Available: <https://doi.org/10.1121/1.1912541>
8. P. R. Stepanishen, "The Time‑Dependent Force and Radiation Impedance on a Piston in a Rigid Infinite Planar Baffle," *Journal of the Acoustical Society of America*, vol. 49, pp. 841–849, Mar. 1971. [Online]. Available: <https://doi.org/10.1121/1.1912424>
9. J. Jensen and N. Svendsen, "Calculation of pressure fields from arbitrarily shaped, apodized, and excited ultrasound transducers," *IEEE Trans. Ultrason., Ferroelect., Freq. Contr.*, vol. 39, no. 2, pp. 262–267, Mar. 1992. [Online]. Available: <http://ieeexplore.ieee.org/document/139123/>
10. D. Garcia, "SIMUS: An open‑source simulator for medical ultrasound imaging. Part I: Theory & examples," *Computer Methods and Programs in Biomedicine*, vol. 218, p. 106726, May 2022. [Online]. Available: <https://linkinghub.elsevier.com/retrieve/pii/S0169260722001122>
11. A. Cigier, F. Varray, and D. Garcia, "SIMUS: An open‑source simulator for medical ultrasound imaging. Part II: Comparison with four simulators," *Computer Methods and Programs in Biomedicine*, vol. 220, p. 106774, 2022. [Online]. Available: <https://www.sciencedirect.com/science/article/pii/S0169260722001602>
12. G. S. Kino, *Acoustic waves: devices, imaging, and analog signal processing*, ser. Prentice‑Hall signal processing series. Englewood Cliffs: Prentice‑Hall, 1987.
13. J. Jensen, D. Gandhi, and W. O'Brien, Jr., "Ultrasound fields in an attenuating medium," in *1993 Proceedings IEEE Ultrasonics Symposium*, Baltimore, MD, USA: IEEE, 1993, pp. 943–946 vol.2. [Online]. Available: <https://ieeexplore.ieee.org/document/5727212/>
14. J. A. Jensen, "A model for the propagation and scattering of ultrasound in tissue," *The Journal of the Acoustical Society of America*, vol. 89, no. 1, pp. 182–190, Jan. 1991. [Online]. Available: <https://pubs.aip.org/jasa/article/89/1/182/678841/>
15. B. A. J. Angelsen, "A Theoretical Study of the Scattering of Ultrasound from Blood," *IEEE Transactions on Biomedical Engineering*, vol. BME‑27, no. 2, pp. 61–67, Feb. 1980.
16. J. Jensen and I. Nikolov, "Fast simulation of ultrasound images," in *2000 IEEE Ultrasonics Symposium. Proceedings*, vol. 2, San Juan, Puerto Rico: IEEE, 2000, pp. 1721–1724. [Online]. Available: <http://ieeexplore.ieee.org/document/921654/>
17. T. L. Szabo, "Time domain wave equations for lossy media obeying a frequency power law," *The Journal of the Acoustical Society of America*, vol. 96, no. 1, pp. 491–500, Jul. 1994. [Online]. Available: <https://doi.org/10.1121/1.410434>
18. M. O'Donnell, E. T. Jaynes, and J. G. Miller, "Kramers–Kronig relationship between ultrasonic attenuation and phase velocity," *The Journal of the Acoustical Society of America*, vol. 69, no. 3, pp. 696–701, Mar. 1981. [Online]. Available: <https://doi.org/10.1121/1.385566>
19. S. Holm, *Waves with Power-Law Attenuation*. Cham: Springer, 2019. [Online]. Available: <https://doi.org/10.1007/978-3-030-14927-7>
20. V. Perrot, M. Polichetti, F. Varray, and D. Garcia, "So you think you can DAS? A viewpoint on delay-and-sum beamforming," *Ultrasonics*, vol. 111, p. 106309, Mar. 2021. [Online]. Available: <https://doi.org/10.1016/j.ultras.2020.106309>
21. D. Garcia, "Make the most of MUST, an open-source Matlab UltraSound Toolbox," in *2021 IEEE International Ultrasonics Symposium (IUS)*, 2021, pp. 1–4. [Online]. Available: <https://doi.org/10.1109/IUS52206.2021.9593605>
22. G. Montaldo, M. Tanter, J. Bercoff, N. Benech, and M. Fink, "Coherent plane-wave compounding for very high frame rate ultrasonography and transient elastography," *IEEE Trans. Ultrason., Ferroelect., Freq. Contr.*, vol. 56, no. 3, pp. 489–506, Mar. 2009. [Online]. Available: <https://doi.org/10.1109/TUFFC.2009.1067>
23. M. F. Rasmussen, T. L. Christiansen, E. V. Thomsen, and J. A. Jensen, "3-D imaging using row-column-addressed arrays with integrated apodization — Part I: Apodization design and line element beamforming," *IEEE Trans. Ultrason., Ferroelect., Freq. Contr.*, vol. 62, no. 5, pp. 947–958, May 2015. [Online]. Available: <https://doi.org/10.1109/TUFFC.2014.006531>
24. C. Kasai, K. Namekawa, A. Koyano, and R. Omoto, "Real-time two-dimensional blood flow imaging using an autocorrelation technique," *IEEE Trans. Sonics Ultrason.*, vol. 32, no. 3, pp. 458–464, May 1985. [Online]. Available: <https://doi.org/10.1109/T-SU.1985.31615>
25. C. Demené, T. Deffieux, M. Pernot, B.-F. Osmanski, V. Biran, J.-L. Gennisson, L.-A. Sieu, A. Bergel, S. Franqueville, and M. Tanter, "Spatiotemporal clutter filtering of ultrafast ultrasound data highly increases Doppler and fUltrasound sensitivity," *IEEE Trans. Med. Imaging*, vol. 34, no. 11, pp. 2271–2285, Nov. 2015. [Online]. Available: <https://doi.org/10.1109/TMI.2015.2428634>
