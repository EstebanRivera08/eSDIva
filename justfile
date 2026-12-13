set windows-shell := ["pwsh.exe", "-c"]

# Print the help message.
@help:
    echo "Usage: just [RECIPE]\n"
    just --list

# Build documentation.
docs:
    uv run python scripts/sync_example_figures.py
    uv run zensical build

# Serve documentation locally for development (rerun to pick up new example figures).
serve-docs:
    uv run python scripts/sync_example_figures.py
    uv run zensical serve

# Clean documentation build artifacts.
clean-docs:
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue .cache/, site/

# Clean graphify non-crucial cache/state (keeps graph.json/html, GRAPH_REPORT.md, manifest.json).
clean-graphify:
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue graphify-out/cache/, graphify-out/cost.json, graphify-out/.graphify_labels.json, graphify-out/.graphify_root, graphify-out/.graphify_python

# Run all tests (without visual regression comparison).
test:
    uv run pytest tests/

# Run every learn/ and applications/ example headless (slow; checks they still run end to end).
test-examples:
    uv run pytest tests/regression/test_examples.py -m examples

# Regenerate the learn/ and applications/ expected figures headless (writes each tier's expected/).
figures:
    $env:ESDIVA_UPDATE_EXPECTED = "1"; Get-ChildItem examples/learn, examples/applications -Filter "*.py" | ForEach-Object { uv run python tests/regression/headless.py $_.FullName }

# Regenerate the golden reference values — only after an intentional numerical change.
regen-golden:
    uv run python tests/regression/test_golden.py

# Regenerate the agent API map (skills/esdiva-simulate/references/api-map.md) after a public API change.
api-map:
    uv run python scripts/gen_api_map.py

# Regenerate the learn notebooks (examples/learn/notebooks/) after editing a learn script.
notebooks:
    uv run python scripts/gen_learn_notebooks.py

# Run all pre-commit hooks.
pre-commit:
    $env:PYTHONUTF8 = "1"; uv run prek run --all-files

# Run pre-commit and create and output .txt file
pre-commit-verbose:
    just pc > precommit_full.txt

# Run tests with coverage report.
coverage:
    uv run pytest tests/ --cov=esdiva --cov-report=term-missing --cov-report=html

# Build the wheel + sdist into dist/ (clears stale artifacts first).
build:
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue dist/
    uv build

# Upload dist/ to PyPI. Irreversible: PyPI never accepts a version twice.
publish:
    uv run twine upload dist/*

# Aliases
alias d := docs
alias cd := clean-docs
alias cg := clean-graphify
alias sd := serve-docs
alias t := test
alias pc := pre-commit
alias cov := coverage
alias pcv := pre-commit-verbose
