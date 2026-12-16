# eSDIva examples

Run any script with `uv run examples/<tier>/<script>.py`. Each one explains its
physics in its first lines and is split into `# %%` cells (run cell by cell in
VS Code, Spyder or Jupyter).

## `learn/` — start here, in order

Each lesson also exists as a Jupyter notebook in `learn/notebooks/` (with an
*Open in Colab* badge). They are generated from the scripts: edit the `.py`, then
run `just notebooks`.

| # | Script | Physics you learn |
|---|--------|-------------------|
| 01 | `01_transducers.py` | apertures are flat patches; delays and apodization |
| 02 | `02_piston_and_bowl_cw.py` | monochromatic field: near field, far field, geometric focus |
| 03 | `03_array_focusing_cw.py` | focal width ≈ λ·F/D |
| 04 | `04_plane_vs_diverging_wave.py` | the delay law shapes the wavefront |
| 05 | `05_pulse_echo_rf.py` | channel RF: one hyperbola per scatterer |
| 06 | `06_rf_to_iq.py` | IQ demodulation: envelope and phase; why Hilbert works |
| 07 | `07_psf_monoelement.py` | PSF of one focused element: move the point, not the probe |
| 08 | `08_psf_multielement.py` | focused lines: the array focuses, no DAS needed; depth of field |
| 09 | `09_ultrafast_das.py` | store the channel data, rebuild the image with DAS |
| 10 | `10_speckle_phantom.py` | conventional vs ultrafast; coherent vs incoherent compounding |
| 11 | `11_doppler_kasai.py` | velocity from the slow-time phase of beamformed IQ; aliasing; power Doppler |
| 12 | `12_rca_psf.py` | 3-D PSF from 2·N wires: receive focus in y, compounding in x |
| 13 | `13_full_matrix_capture.py` | N × N signals, reciprocity |
| 14 | `14_attenuation.py` | α·f^y loss with depth |
| 15 | `15_why_sdi_python.py` | the SDI trick, and a recap of the Python used |

## `features/` — one capability per script

`brain_atlas_targeting.py` (needs `uv sync --extra atlas`), `petri_dish_setup.py`,
`import_fieldii_probe.py`, `matrix_steered_pw_3d.py`, `pitch_catch_two_probes.py`,
`transform_and_refocus.py`, `custom_surface_element.py`, `elevation_lens_profile.py`, `lens_phase_center.py`, `sparse_spiral_array.py`.

## `advanced/` — case studies (minutes to hours)

Five numbered studies, each a folder of step scripts with its own README:
`01_rca_xam_sound_sheet/`, `02_3d_phantom_volume/`, `03_flow_doppler/`,
`04_multilens/` (lens element fit, then the matrix PSF) and `05_vector_flow_spiral/`.
Set `SAVE_FIG = True` in `advanced/config.py` to write
their figures to `out/` instead of opening windows.

## Expected figures

Every tier or study has an `expected/` folder holding the figures a correct run
produces (the same images the documentation shows), named after the script that
makes them: `learn/expected/07_psf_monoelement_1.png` is the first figure of `07_psf_monoelement.py`. Run
the example and compare.

Running an example never overwrites `expected/`. Maintainers regenerate it on
purpose: `just figures` for `learn/` and `features/` (headless), or
`ESDIVA_UPDATE_EXPECTED=1` for an `advanced/` study. The docs build copies every
`expected/` folder into the site. `just test-examples` checks every example still runs.
Developer scripts (interactive SDI slider, Doppler bias budget, video maker) live in
`tools/`.
