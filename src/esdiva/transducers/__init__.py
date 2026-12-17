"""Transducer geometry classes for the eSDIva acoustic simulator.

Notes
-----
**Array transducers** (multi-element, electronic steering):

- ``LinearArrayTransducer`` -- 1-D row of rectangular elements, optional elevation lens.
- ``MatrixArrayTransducer`` -- 2-D grid of rectangular elements, or of any single
  element (``element=``, e.g. a lens cap).
- ``RowColumnAddressedTransducer`` -- RCA probe: one N×N matrix wired by columns and
  by rows (``.matrix``, and the linear arrays ``.columns`` and ``.rows``).

**Mono-element transducers** (geometric focusing, no electronic delays):

- ``FlatCircularTransducer`` -- Flat piston disc.
- ``ConcaveCircularTransducer`` -- Spherically curved bowl (HIFU / TUS).
- ``ConvexCircularTransducer`` -- Spherically convex dome; virtual focus behind
  transducer. Models transducers with acoustic refractive lenses.
- ``FocusedCircularTransducer`` -- Circular-disk aperture with single-axis curvature
  (line focus).
- ``RadialProfileTransducer`` -- Arbitrary axisymmetric surface ``z(r)`` (dome, bowl,
  aspheric lens).
- ``ElevationProfileTransducer`` -- Rectangular element curved along elevation by any
  profile ``z(y)`` (the element of a lensed linear/convex array).

**Composite arrays**:

- ``CustomTransducer`` -- Assemble any number of mono-element transducers at
  arbitrary positions and orientations (e.g. TUS helmet).

**Field II import**:

- ``FieldIITransducer`` -- Transducer built from ``xdc_get(Th, 'all')`` patch data.
- ``from_fieldii_xdc_data`` -- Factory: parse ``xdc_get`` struct → FieldIITransducer.
- ``from_fieldii_rect_data`` -- Factory: 26-row ``xdc_get(Th, 'rect')`` matrix →
  FieldIITransducer.
- ``from_fieldii_patch_arrays`` -- Factory: explicit patch arrays → FieldIITransducer.

**Pre-defined transducers**:

- ``LinearArrayExample`` -- 128-element linear array (clinical probe).
- ``MatrixArrayExample`` -- 55x55 matrix array (research probe).
- ``RCA`` -- 64 + 64 row-column probe at 15.6 MHz.

**Utilities**:

- ``available_transducers()`` -- List all exported class names.
"""

from .base import TransducerBase
from .circular import (
    ConcaveCircularTransducer,
    ConvexCircularTransducer,
    FlatCircularTransducer,
    FocusedCircularTransducer,
)
from .custom import CustomTransducer
from .elevation import ElevationProfileTransducer
from .fieldii_compat import (
    FieldIITransducer,
    from_fieldii_patch_arrays,
    from_fieldii_rect_data,
    from_fieldii_xdc_data,
)
from .linear import LinearArrayTransducer, ConvexArrayTransducer
from .matrix import MatrixArrayTransducer
from .radial import RadialProfileTransducer
from .rca import RowColumnAddressedTransducer
from .saved_transducers import RCA, LinearArrayExample, MatrixArrayExample

__all__ = [
    # Base
    "TransducerBase",
    # Array transducers
    "LinearArrayTransducer",
    "ConvexArrayTransducer",
    "MatrixArrayTransducer",
    "RowColumnAddressedTransducer",
    # Mono-element transducers
    "FlatCircularTransducer",
    "ConcaveCircularTransducer",
    "ConvexCircularTransducer",
    "FocusedCircularTransducer",
    "RadialProfileTransducer",
    "ElevationProfileTransducer",
    # Composite
    "CustomTransducer",
    # Field II import
    "FieldIITransducer",
    "from_fieldii_xdc_data",
    "from_fieldii_rect_data",
    "from_fieldii_patch_arrays",
    # Pre-defined
    "LinearArrayExample",
    "MatrixArrayExample",
    "RCA",
]


def available_transducers() -> list:
    """Return the names of the concrete transducer classes.

    Excludes the abstract base and the Field II factory functions — only the
    instantiable transducer types.

    Returns
    -------
    list of str
        Names of all concrete transducer classes.
    """
    return [
        name
        for name in __all__
        if isinstance(obj := globals()[name], type)
        and issubclass(obj, TransducerBase)
        and obj is not TransducerBase
    ]
