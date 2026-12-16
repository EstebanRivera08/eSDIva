# CLAUDE.md

Guidance for Claude Code working in this repo. Loaded every session, so it holds only
what every task needs: the change rules, where to look, commands, and conventions.
Detail lives in path-scoped rules (`.claude/rules/`, auto-loaded when you touch the
matching files), the user skills (`skills/`), and the generated API map.

eSDIva is a Python acoustic field simulator based on the Tupholme–Stepanishen Spatial
Impulse Response (SIR) method: transducers are collections of rectangular patches, and
pressure fields / pulse-echo RF come from convolving their SIRs with the excitation.
**Close to release** — stability beats cleverness.

## Change Rules — read first

**Stop and ask before** (describe the plan, wait for an explicit OK):

1. **Any public API change** — renaming/removing/reordering a parameter, changing a
   default, a return shape, units or sign convention. A new *optional* keyword is fine,
   but say so. If `tests/integration/test_api_map.py` fails after your edit, you changed
   the public API: stop and ask; never run `just api-map` just to silence it.
2. **Any change to numerical output** — if `tests/regression/test_golden.py` fails,
   stop and ask; never run `just regen-golden` on your own.
3. **Edits under `src/esdiva/hsir/`** (core SIR engine).
4. **Large changes** — more than ~3 files or ~150 changed lines, moving/renaming
   files, deleting files, refactors not requested, new dependencies (`uv add`).
5. **Commits and pushes.**

`permissions.ask` in `.claude/settings.json` also makes the harness prompt the user
for `hsir/` edits, `just regen-golden`, `just api-map`, file deletion, commit and push
— even if these rules are missed.

**Always:**

- Smallest diff that solves the asked task. No drive-by refactors or renames; list
  unrelated problems you notice instead of fixing them.
- Before saying "done": run the targeted tests plus `just test` (or at least
  `test_golden.py`, `test_api_map.py`, `test_skill_templates.py`) and `just pc`.
  Report failures verbatim; never weaken a test or tolerance to make it pass.
- Never assert an untested physical cause — label it a hypothesis and run the doubt
  cycle (`.claude/rules/coding-guidelines.md`).
- After an approved public API, default or convention change: update
  `skills/esdiva-simulate/references/`, rerun `just api-map`, update `docs/`.

## Where to Look (by task)

| Task | Read first |
|---|---|
| Write/run a simulation, answer a usage question | `/esdiva` skill → `skills/esdiva-simulate/` (SKILL.md, `references/`) |
| Find a public function or its signature | `skills/esdiva-simulate/references/api-map.md` (generated, `file:line`) |
| Find code, callers, relationships | `graphify query "<question>"` / `graphify path "A" "B"`, then the source |
| Edit `hsir/`, `emission/`, `reception/`, `transducers/` | auto-loaded: `physics-context`, `risky-implementations` (+ `transducers`, `attenuation`) |
| Reception, beamforming, `Field`, RF I/O, imaging studies | auto-loaded `simulation-pipeline` rule + `references/reception.md` |
| Physics question, artefact diagnosis | `esdiva-physics` agent; doubt cycle before any causal claim |
| Figures, 3-D scenes, movies | `esdiva-plot` agent, `references/visualization.md` |
| Docs site, examples, user skills | auto-loaded `docs-and-skills` rule |
| Past findings, user preferences | auto-memory (`MEMORY.md` index) |
| Release | `/release NEW_VERSION` |

"The docs" / "documentation" = the `docs/` folder (Zensical site).

## Commands

`uv` for dependencies, `just` as command runner.

```bash
uv sync                # install + sync venv
uv run <script.py>     # run a script
just test              # tests with coverage (alias: just t)
just test-examples     # every examples/learn + features script, headless
just pre-commit        # ruff, ruff-format, ty, codespell, numpydoc (alias: just pc)
just docs              # build docs → site/   (just serve-docs: hot reload)
just regen-golden      # ASK FIRST — only after an approved numerical change
just api-map           # ASK FIRST — only after an approved public API change
```

## Module Map

| Module | Role | Care |
|---|---|---|
| `hsir/` | SIR engine: `sir_temporal` (sampled h(t)), `sir_spectral` (closed-form H(ω)), `sir_paired` | **core — ask first** |
| `transducers/` | geometry: linear/convex/matrix/RCA arrays, pistons, lenses, Field II import | keep backward compatible |
| `emission/` | `Emission` — pressure fields | primary API |
| `reception/` | `Reception` (+ `ReceptionConventional` backend, pedagogic `ReceptionPaired`) — pulse-echo RF | primary API |
| `attenuation/` | causal power-law transfer functions | |
| `beamforming/` | `RF2IQ` → `DAS(data, coords, tx, rx, pixels)` (standard IQ pipeline; RCA bars too), Doppler (`svd_clutter_filter`, `kasai_velocity`), `DAS_focused_scanline`, `envelope_db` | |
| `fields.py` | `Field` — move/resample/combine volumes | |
| `io/` | `RFDataset` checkpoint store, HDF5 export | |
| `plotting/` | Matplotlib 2-D, PyVista 3-D, `scene_style` | |
| `utilities/` | helpers, `make_phantom`, brain atlas (BrainGlobe) | |

## Conventions

- **Units**: user-facing APIs in mm (`_mm` suffix); internals in SI (m, s).
- **Axes**: X lateral (across elements) · Y elevation · Z axial (depth).
- **Medium defaults**: `c=1540` m/s · `rho=1.0` · `fs=100e6` Hz · `alpha0=None` (no attenuation).
- **Outputs**: monochromatic → `|P(r, fc)|`, shape `(Nx, Ny, Nz)`; transient → SIGNED
  pressure in Pa, shape `(Nt, Nx, Ny, Nz)` with `coords["t0"]`, `coords["dt"]`.
  Reception RF → `(Erx, Nt)`; `coords["t0"]` is the beamforming reference (pulse lag
  already removed).
- **SIR methods** (Emission and Reception): `"spectral"` or temporal `"temporal"`
  (= `"sdi"`), `"fst"`, `"auto"`; same physics, same results. `method=None` picks the
  measured-fastest per call.
- **Transducer pose**: `transform(T)` / `aim(...)` move all geometry; simulators
  snapshot geometry, so call `sim.set("transducer", t)` (Emission) or
  `sim.set("tx"/"rx", t)` (Reception) after moving.
- **Docstrings**: written for ultrasound researchers, physics first, self-sufficient —
  never cite a markdown file from code (`.claude/rules/coding-guidelines.md`).

## Key Gotchas (one line each — history in `.claude/rules/risky-implementations.md`)

1. SDI double cumsum accumulates in float64, writes float32; SIR tests use `rtol=0.005, atol=0.005×peak`.
2. All-patches SIR ≠ Σ per-element SIR (float32, ~5e-8) — never `atol=0`.
3. PE-SDI on-axis lag must be 0 — guarded by `test_method_agreement.py`.
4. Attenuation dispersion is referenced at `fc`; the y=1 phase sign was once flipped.
5. Global and per-element drives take different paths (one combined SIR vs per-element groups) and must agree — `test_uniform_per_element_matches_global`.
6. After editing numba kernels clear the whole cache: `Get-ChildItem -Path src\esdiva -Recurse -Include *.nbi,*.nbc | Remove-Item -Force`.
7. Emission `method=None` chooses by measurement — re-benchmark before changing the rule.
8. Elevation-lens sag is signed and reception SUBTRACTS it from `t0`; a sign flip only shifts the image. `elevation_focus_mm` is a radius.
9. Emission is in Pa because `H` is the continuous spectrum (no hidden `fs`).

## graphify

Knowledge graph at `graphify-out/`. Use `graphify query` / `path` / `explain` before
grepping; `GRAPH_REPORT.md` only for broad architecture review. After code changes:
`graphify update .` (AST-only, free).
