"""Turn every ``examples/learn/*.py`` lesson into a Jupyter notebook.

The scripts are the single source: their ``# %% Title`` cells become a markdown
heading plus a code cell, a `# %% [markdown]` cell becomes the short note under
the next heading, and the docstring becomes the intro. Output goes to
``examples/learn/notebooks/`` with no outputs, so diffs stay readable. Run with
``just notebooks`` after editing a lesson; ``tests/integration/test_learn_notebooks.py``
fails when the committed notebooks are stale.
"""

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEARN = ROOT / "examples" / "learn"
OUT = LEARN / "notebooks"
COLAB = "https://colab.research.google.com/github/EstebanRivera08/eSDIva/blob/main/examples/learn/notebooks/"
HOW_TO = "https://estebanrivera08.github.io/eSDIva/examples/#notebooks"
SETUP = """\
# Only runs on Google Colab: installs eSDIva there. Skipped on your own computer.
import sys

if "google.colab" in sys.modules:
    %pip install -q "esdiva[jupyter]"
    import pyvista as pv
    from google.colab import output

    output.enable_custom_widget_manager()  # Let Colab show interactive widgets.
    pv.set_jupyter_backend("html")  # 3-D scenes you can rotate, no server needed."""


def colab_badge(name: str) -> str:
    return f"[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB}{name})"


def _cell(kind: str, text: str) -> dict:
    lines = text.strip("\n").splitlines(keepends=True)
    cell = {"cell_type": kind, "metadata": {}, "source": lines}
    if kind == "code":
        cell |= {"execution_count": None, "outputs": []}
    return cell


def _split(script: Path) -> tuple[str, str, list[tuple[str, str]]]:
    """Return (title, intro, [(cell title, cell code), ...]) of one lesson."""
    source = script.read_text(encoding="utf-8")
    doc = ast.get_docstring(ast.parse(source))
    title, _, intro = doc.partition("\n")
    body = source.split("# %%", 1)[1]
    cells = []
    for chunk in body.split("\n# %%"):
        head, _, code = chunk.partition("\n")
        cells.append((head.strip(), code))
    return title, intro.strip(), cells


def render() -> dict[str, str]:
    """Return {notebook file name: JSON text} for every lesson."""
    scripts = sorted(LEARN.glob("[0-9][0-9]_*.py"))
    lessons = [(s.stem + ".ipynb", *_split(s)) for s in scripts]
    notebooks = {}
    for i, (name, title, intro, cells) in enumerate(lessons):
        header = (
            f"# {title}\n\n{colab_badge(name)}\n\n{intro}\n\n"
            f"*New to notebooks? [How to run these lessons]({HOW_TO}).*"
        )
        nb_cells = [_cell("markdown", header), _cell("code", SETUP)]
        note = ""  # Text of a `# %% [markdown]` cell, shown under the next heading.
        for head, code in cells:
            if head.startswith("[markdown]"):
                note = "\n".join(line.removeprefix("#").removeprefix(" ") for line in code.strip().splitlines())
                continue
            text = f"## {head}\n\n{note}" if note else f"## {head}"
            nb_cells += [_cell("markdown", text), _cell("code", code)]
            note = ""
        if i + 1 < len(lessons):
            next_name, next_title = lessons[i + 1][:2]
            nb_cells.append(_cell("markdown", f"**Next:** [{next_title}]({next_name})"))
        nb = {
            "cells": nb_cells,
            "metadata": {
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3",
                },
                "language_info": {"name": "python"},
            },
            "nbformat": 4,
            "nbformat_minor": 4,
        }
        notebooks[name] = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    return notebooks


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for stale in OUT.glob("*.ipynb"):
        stale.unlink()  # A deleted lesson loses its notebook too.
    notebooks = render()
    for name, text in notebooks.items():
        (OUT / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {len(notebooks)} notebooks -> {OUT.relative_to(ROOT)}", file=sys.stderr)
