# MR Gym developer commands. `make` or `make help` lists them.
PYTHON ?= python
MRGYM ?= mrgym
JOBS ?= 3
IDS = $(shell $(MRGYM) list --json | $(PYTHON) -c "import json, sys; print(' '.join(r['id'] for r in json.load(sys.stdin)))")

export OMP_NUM_THREADS ?= 1

.DEFAULT_GOAL := help
.PHONY: help test lint generate check validate figures golden

help:
	@echo "make test       run the tests, every file in its own process (JOBS=3 at a time)"
	@echo "make lint       ruff check"
	@echo "make generate   regenerate the cards under envs/ and the generated pages and blocks"
	@echo "make check      fail if a generated file or a link is stale, or if an id fails its check"
	@echo "make validate   physics checks against analytic formulas, as a table"
	@echo "make figures    redraw the figures (needs matplotlib)"
	@echo "make golden     check the golden files (regenerate: python tools/golden.py --write)"

# One file per process: a single process over the whole suite grows past 6 GB.
test:
	ls tests/test_*.py | xargs -P $(JOBS) -I{} $(PYTHON) -m pytest -q -p no:cacheprovider {}

lint:
	$(PYTHON) -m ruff check

generate:
	$(PYTHON) tools/generate.py

check:
	$(PYTHON) tools/generate.py --check
	$(PYTHON) tools/check_links.py
	$(PYTHON) docs/experiments/27b/report.py --check
	@for id in $(IDS); do echo "mrgym check $$id"; $(MRGYM) check $$id || exit 1; done

validate:
	$(MRGYM) validate

figures:
	$(PYTHON) tools/figures/make_all.py

golden:
	$(PYTHON) tools/golden.py --check
