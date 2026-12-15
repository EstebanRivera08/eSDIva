"""Copy every example's ``expected/`` figures into the docs tree before a build.

Each example keeps the figures it should produce in an ``expected/`` folder next to
its script, so a user opening the example sees what a correct run looks like. The
docs site can only serve files inside ``docs/``, so this mirrors them to
``docs/examples/expected/`` (gitignored), dropping the ``expected`` path component:

    examples/learn/expected/07_psf_monoelement_1.png
        -> docs/examples/expected/learn/07_psf_monoelement_1.png
    examples/advanced/05_vector_flow_spiral/expected/slices.png
        -> docs/examples/expected/advanced/05_vector_flow_spiral/slices.png

Run by ``just docs`` / ``just serve-docs`` and the docs CI workflow.
"""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
DEST = ROOT / "docs" / "examples" / "expected"

shutil.rmtree(DEST, ignore_errors=True)  # Figures deleted from an example vanish too.
for folder in sorted(EXAMPLES.rglob("expected")):
    dest = DEST / folder.parent.relative_to(EXAMPLES)
    shutil.copytree(folder, dest, dirs_exist_ok=True)  # advanced/ holds studies too.
print(f"synced {sum(1 for p in DEST.rglob('*') if p.is_file())} figures -> {DEST}")
