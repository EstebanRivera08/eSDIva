"""
Shared output configuration for the advanced case studies.

Every case study keeps the figures a correct run produces in ``expected/`` next to
its script; the documentation shows those. Running a study never touches them:

- ``SAVE_FIG = False`` (default): figures open in windows.
- ``SAVE_FIG = True``: figures are written to ``out/`` next to the script, to
  compare against ``expected/``.
- ``ESDIVA_UPDATE_EXPECTED=1`` (maintainers): figures overwrite ``expected/``.
"""

import os
from pathlib import Path

UPDATE_EXPECTED = os.environ.get("ESDIVA_UPDATE_EXPECTED", "0") == "1"

# Set to True to save figures to out/ instead of showing them.
SAVE_FIG = UPDATE_EXPECTED or False

# Resolution multiplier for saved screenshots (higher = sharper, slower).
SCALE = 3


def fig_folder(script: str) -> Path:
    """Where the script calling this saves its figures: ``expected/`` or ``out/``."""
    return Path(script).resolve().parent / ("expected" if UPDATE_EXPECTED else "out")
