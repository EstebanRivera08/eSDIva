---
icon: lucide/book-open-check
---

# Examples

Three tiers, from first contact to full research studies. Every script is short,
runs on its own, and explains its physics in its first lines.

Every Learn lesson comes two ways: a Python **script** and a Jupyter **notebook**.
No install at all? Click **Open in Colab** and run it in your browser.
New to notebooks? Read [Scripts or notebooks?](#notebooks) first.

## Learn — start here

<div class="grid cards gallery" markdown>

-   [![3-D PSF of a row-column probe](expected/learn/12_rca_psf_2.png)](learn/12_rca_psf.md)

    **3-D PSF of a row-column probe**

-   [![Speckle and compounding](expected/learn/10_speckle_phantom_2.png)](learn/10_speckle_phantom.md)

    **Speckle and compounding**

-   [![Doppler with Kasai](expected/learn/11_doppler_kasai_2.png)](learn/11_doppler_kasai.md)

    **Doppler with Kasai**

</div>

One physical idea per script, 40–80 lines, in this order:

| # | Example | You learn | Notebook | Online |
|---|---------|-----------|----------|--------|
| 01 | [Transducers](learn/01_transducers.md) | an aperture is a set of small patches; delays and apodization | [download](https://github.com/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/01_transducers.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/01_transducers.ipynb) |
| 02 | [Piston & bowl (monochromatic)](learn/02_piston_and_bowl_cw.md) | near field, far field, geometric focusing | [download](https://github.com/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/02_piston_and_bowl_cw.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/02_piston_and_bowl_cw.ipynb) |
| 03 | [Array focusing (monochromatic)](learn/03_array_focusing_cw.md) | focal width ≈ λ·F/D | [download](https://github.com/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/03_array_focusing_cw.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/03_array_focusing_cw.ipynb) |
| 04 | [Plane vs diverging wave](learn/04_plane_vs_diverging_wave.md) | the delay law shapes the transient wavefront | [download](https://github.com/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/04_plane_vs_diverging_wave.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/04_plane_vs_diverging_wave.ipynb) |
| 05 | [Pulse-echo RF](learn/05_pulse_echo_rf.md) | channel data: one hyperbola per scatterer | [download](https://github.com/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/05_pulse_echo_rf.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/05_pulse_echo_rf.ipynb) |
| 06 | [RF to IQ](learn/06_rf_to_iq.md) | IQ demodulation: envelope and phase; why IQ halves the data | [download](https://github.com/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/06_rf_to_iq.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/06_rf_to_iq.ipynb) |
| 07 | [PSF of a single element](learn/07_psf_monoelement.md) | PSF of one focused element: move the point, not the probe | [download](https://github.com/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/07_psf_monoelement.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/07_psf_monoelement.ipynb) |
| 08 | [PSF of an array: focused lines](learn/08_psf_multielement.md) | focused lines: the array focuses, no DAS needed | [download](https://github.com/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/08_psf_multielement.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/08_psf_multielement.ipynb) |
| 09 | [Ultrafast imaging: delay-and-sum](learn/09_ultrafast_das.md) | store the channel data, rebuild the image with DAS | [download](https://github.com/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/09_ultrafast_das.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/09_ultrafast_das.ipynb) |
| 10 | [Speckle phantom](learn/10_speckle_phantom.md) | conventional vs ultrafast; coherent vs incoherent compounding | [download](https://github.com/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/10_speckle_phantom.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/10_speckle_phantom.ipynb) |
| 11 | [Doppler (Kasai)](learn/11_doppler_kasai.md) | velocity from the slow-time phase of beamformed IQ; aliasing; power Doppler | [download](https://github.com/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/11_doppler_kasai.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/11_doppler_kasai.ipynb) |
| 12 | [RCA probe PSF](learn/12_rca_psf.md) | 3-D PSF from 2·N wires: receive focus in y, compounding in x | [download](https://github.com/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/12_rca_psf.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/12_rca_psf.ipynb) |
| 13 | [Full matrix capture](learn/13_full_matrix_capture.md) | N × N signals, reciprocity | [download](https://github.com/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/13_full_matrix_capture.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/13_full_matrix_capture.ipynb) |
| 14 | [Attenuation](learn/14_attenuation.md) | α·f^y loss with depth, and why a pulse loses less | [download](https://github.com/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/14_attenuation.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/14_attenuation.ipynb) |
| 15 | [Why SDI, and Python for your project](learn/15_why_sdi_python.md) | the SDI trick, and a recap of the Python used | [download](https://github.com/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/15_why_sdi_python.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/15_why_sdi_python.ipynb) |

## Scripts or notebooks? { #notebooks }

Same code, two ways to run it. Pick the one you like.

- **Script** (`.py`): runs top to bottom in one go; plots open in their own windows.
  ```bash
  uv run examples/learn/01_transducers.py
  ```
- **Notebook** (`.ipynb`): runs one cell at a time (++shift+enter++); plots appear
  right under the cell. Good for trying things: change a number, rerun the cell.
    - **VS Code**: open the `.ipynb`, click *Select Kernel* (top right) →
      *Python Environments* → your project's `.venv`. If asked to install
      `ipykernel`, say yes.
    - **JupyterLab**: `uv run --with jupyterlab jupyter lab`, then open the file.
    - **Colab** (nothing to install): click *Open in Colab*, then
      *Runtime → Run all*. The first cell installs eSDIva (about a minute).
- Odd results in a notebook? *Restart* the kernel and *Run all*: cells remember
  variables from earlier runs, even ones you deleted.
- Each script's `# %%` lines split it into the same cells, so VS Code and Spyder can
  also run a script cell by cell.

For the details behind each call, follow the *Docs* link at the top of every
lesson, or browse the [API reference](../api/index.md).

## Applications

Real setups built from the same pieces.

<div class="grid cards gallery" markdown>

-   [![Brain targeting](expected/applications/brain_atlas_targeting_1.png)](applications/brain_atlas_targeting.md)

    **Brain targeting**

-   [![Lab setup from CAD](expected/applications/petri_dish_setup_1.png)](applications/petri_dish_setup.md)

    **Lab setup from CAD**

-   [![Any curved element](expected/applications/custom_surface_element_1.png)](applications/custom_surface_element.md)

    **Any curved element**

</div>

- [Brain atlas targeting](applications/brain_atlas_targeting.md): focus on a rat brain region (needs the `atlas` extra).
- [STL lab setup](applications/petri_dish_setup.md): a focused beam inside a Petri dish loaded from CAD.
- [Import a Field II probe](applications/import_fieldii_probe.md): reuse an `xdc_get(Th, 'rect')` export.
- [Matrix steered plane wave (3-D)](applications/matrix_steered_pw_3d.md): 2-D steering, 3-D animation.
- [Pitch-catch, two probes](applications/pitch_catch_two_probes.md): place probes anywhere with `aim`.
- [Move & refocus a probe](applications/transform_and_refocus.md): delays follow the new pose.
- [Custom curved element](applications/custom_surface_element.md): an aspheric cap; radial vs cartesian tiling.
- [Sparse spiral array](applications/sparse_spiral_array.md): grating lobes of a periodic matrix vs a sparse spiral.

## Advanced case studies

<div class="grid cards gallery" markdown>

-   [![3-D vector flow](expected/advanced/05_vector_flow_spiral/step7_vector_flow.gif)](advanced/05_vector_flow_spiral.md)

    **3-D vector flow**

-   [![3-D B-mode volume](expected/advanced/02_3d_phantom_volume/vermon_volume_3d.png)](advanced/02_3d_phantom_volume.md)

    **3-D B-mode volume**

-   [![Nonlinear sound sheet](expected/advanced/01_rca_xam_sound_sheet/step3_sheet_in_3d.png)](advanced/01_rca_xam_sound_sheet.md)

    **Nonlinear sound sheet**

</div>

Full studies and paper reproductions. They run for minutes to hours and assume the
Learn tier.

Numbered in reading order; each folder splits its study into step scripts and a
README that opens every step with a question and ends with what was learnt.

1. [RCA xAM sound sheet](advanced/01_rca_xam_sound_sheet.md): a nonlinear sound-sheet sequence from linear fields and `Field` arithmetic.
2. [3-D phantom volume](advanced/02_3d_phantom_volume.md): diverging-wave matrix acquisition, `das_volume`, compounding, metrics.
3. [Ultrafast compound Doppler](advanced/03_flow_doppler.md): Bercoff 2011 replicated on a moving phantom.
4. [Multilens probe](advanced/04_multilens.md): a lens element fitted as a rigid cap, then the 252-cap matrix PSF.
5. [Spiral vector flow](advanced/05_vector_flow_spiral.md): 3-D vector Doppler with a sparse spiral of those caps.

Each example's figures live next to its script in an `expected/` folder
(`examples/learn/expected/`, `examples/advanced/<study>/expected/`, ...): run the
example and compare your output with them.
