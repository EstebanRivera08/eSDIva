---
paths:
  - "docs/**"
  - "examples/**"
  - "skills/**"
  - "scripts/**"
  - "zensical.toml"
  - "AGENTS.md"
  - ".claude-plugin/**"
---

# Docs Site and User Skills

When the user says **"documentation"** or **"the docs"**, they mean the `docs/`
folder (Zensical/MkDocs site). Update the relevant `.md` there whenever the
corresponding code changes.

## Documentation System

Framework: **Zensical** (MkDocs-based). Config: `zensical.toml` (root). Pages under
`docs/` (`index.md`, `user-guide/*.md`, `api/*.md`, `examples/*.md`). Add a new page
by creating `docs/<section>/newpage.md` and adding it to `nav` in `zensical.toml`.
Page frontmatter sets the nav icon (`icon: lucide/<name>`). Theme/palette configured
under `[project.theme]`. Example figures live next to their script in `expected/`
(`examples/learn/expected/07_psf_monoelement_1.png`, `examples/advanced/<study>/expected/`),
named after the script; `scripts/sync_example_figures.py` (run by `just docs`/
`serve-docs` and CI) copies them to the gitignored `docs/examples/expected/`, which
docs pages link to.
Every page is built into its own folder (`page.md` -> `page/index.html`): Markdown
image links are rewritten for that, **raw HTML is not**. A `<video><source src=...>` or
`<img src=...>` in a docs page needs one extra `../` (from
`docs/examples/advanced/x.md`: `src="../../expected/advanced/x/movie.mp4"`), or the
video silently shows nothing. Running an example never writes `expected/` — only
`ESDIVA_UPDATE_EXPECTED=1` / `just figures`. User-guide-only images: `docs/user-guide/assets/`.
Learn notebooks (`examples/learn/notebooks/*.ipynb`, with Colab badges) are GENERATED from
the learn scripts (`just notebooks` → `scripts/gen_learn_notebooks.py`); never edit them by
hand — `tests/integration/test_learn_notebooks.py` fails when they are stale.

## User-Facing Agent Skills (`skills/`)

`skills/` holds portable Agent Skills for **users** of the package (distinct from
`.claude/skills/`, which are maintainer skills for work inside the repo). Plain
`SKILL.md` + `name`/`description` front matter, so Claude Code, Codex (`.agents/skills/`)
and OpenCode all read them unchanged; the repo root doubles as a Claude Code plugin
(`.claude-plugin/`). Two skills: `esdiva-simulate` (SKILL.md + `references/`
transducers, emission, reception, visualization, physics + four `# %%`-celled
templates) and `esdiva-contribute` (issue + small-PR workflow).
`tests/integration/test_skill_templates.py` executes every template, so a public API
change fails CI instead of a user's first session.
`skills/esdiva-simulate/references/api-map.md` is GENERATED (`just api-map` →
`scripts/gen_api_map.py`): every public signature + `file:line` + a module-ownership
table, read by the `/esdiva` skill and agents before any source. `tests/integration/test_api_map.py`
fails when it is stale — rerun `just api-map` after a public API change. Keep the references in sync when
a public API, convention or default changes — they are documentation users read
without the code. Install matrix: `skills/README.md`. Root `AGENTS.md` points
non-Claude agents at both this file and `skills/`.
