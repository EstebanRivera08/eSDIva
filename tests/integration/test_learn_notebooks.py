"""The learn notebooks must match their scripts, or beginners run stale code."""

import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_learn_notebooks_are_current():
    gen = runpy.run_path(str(ROOT / "scripts" / "gen_learn_notebooks.py"))
    expected = gen["render"]()
    on_disk = {
        p.name: p.read_text(encoding="utf-8") for p in gen["OUT"].glob("*.ipynb")
    }
    assert on_disk == expected, "Learn notebooks are stale: run `just notebooks`."
