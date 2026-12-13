---
icon: lucide/waves
hide:
  - toc
---

<div class="hero-banner" markdown>

# eSDIva

**Efficient Sparse Delta Integration for Vectorized Acoustics.**

Ultrasound pressure-field simulation for arbitrary transducer geometries — fast and exact. Built on the Tupholme–Stepanishen Spatial Impulse Response formulation and accelerated by the SDI method.

[![PyPI](https://img.shields.io/pypi/v/esdiva?color=9575cd&logo=pypi&logoColor=white&label=PyPI)](https://pypi.org/project/esdiva/)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-00897b?logo=python&logoColor=white)](https://pypi.org/project/esdiva/)
[![DOI](https://img.shields.io/badge/DOI-10.48550%2FarXiv.2608.26891-b31b1b)](https://doi.org/10.48550/arXiv.2608.26891)
[![License](https://img.shields.io/github/license/EstebanRivera08/eSDIva?color=9575cd)](https://github.com/EstebanRivera08/eSDIva/blob/main/LICENSE)

[Get Started :lucide-arrow-right:](user-guide/getting-started.md){ .md-button .md-button--primary }
[Learn by example :lucide-graduation-cap:](examples/index.md){ .md-button }
[GitHub :lucide-github:](https://github.com/EstebanRivera08/eSDIva){ .md-button }

</div>

---

## Install

=== "From PyPI"

    ```bash
    uv add "esdiva[all]"          # or:  pip install "esdiva[all]"
    ```

    `[all]` switches on every optional feature. See
    [Installation](user-guide/installation.md) to install a slimmer subset.

=== "From GitHub"

    ```bash
    uv add "esdiva[all] @ git+https://github.com/EstebanRivera08/eSDIva.git"
    ```

=== "Development"

    ```bash
    git clone https://github.com/EstebanRivera08/eSDIva.git
    cd eSDIva && uv sync
    ```

---

## Quickstart

```python
import esdiva as diva

# 64-element linear array focused at 30 mm depth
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

# Field grid (all distances in mm)
field_points = {
    "x_extent": [-5, 5],
    "y_extent": [-0.5, 0.5],
    "z_extent": [5, 55],
    "dx": 0.1,
    "dy": 1.0,
    "dz": 0.2,
}

# Run monochromatic simulation and visualize
sim = diva.Emission(tx, monochromatic=True)
p, coords = sim(field_points)
diva.plot2D_pressure_slices(p, coords=coords, db_scale=True, vmin=-40)
```

---

## Why eSDIva

!!! tip "Sparse Delta Integration — the core of eSDIva"
    The **SDI** method reformulates the spatial impulse response as a sparse train
    of Dirac deltas integrated in time or frequency, evaluated with **Numba-parallel
    CPU kernels** (no GPU required). Against Field II on the same machine it runs
    **20–190× faster for emission** and **40–70× faster for reception (RF)** — with
    **negligible difference from Field II** (RF correlation 0.991–0.9999) — making
    full RF and phantom simulations practical on a laptop.

<div class="grid cards" markdown>

-   :lucide-zap: **SDI — very fast SIR**

    ---

    Sparse Delta Integration in time **and** frequency domain. 20–190× emission and
    40–70× reception speedup over Field II, Field II-accurate.

-   :lucide-cpu: **Numba-parallel, CPU-only**

    ---

    Parallel JIT kernels run on any multi-core CPU. No CUDA, no GPU dependency —
    fast RF simulation anywhere.

-   :lucide-activity: **Emission & Reception**

    ---

    monochromatic / transient / attenuated emission fields, and full pulse-echo **RF** for
    PSF, phantom, FMC, and sequence (PW/DW) studies.

-   :lucide-radio-tower: **Rich transducer library**

    ---

    Linear, convex, matrix arrays; flat, concave, convex, focused circular
    mono-elements; fully custom geometries. Import Field II probes.

-   :lucide-box: **3-D visualization**

    ---

    Interactive PyVista scenes: transducer geometry, pressure volumes, STL meshes,
    and brain anatomy composed in one renderer.

-   :lucide-brain: **Brain atlas integration**

    ---

    Map acoustic fields onto anatomy via BrainGlobe. Rat and mouse atlases out of
    the box.

</div>

!!! note "Background theory"
    The SIR/SDI derivations are covered in the accompanying eSDIva paper — see
    [Citing eSDIva](citing.md).
