.PHONY: install install-dev lint format typecheck test test-ml test-live test-gui coverage check run gui app app-lite install-app benchmark benchmark-update benchmark-generate clean

PYTHON ?= python3.13
VENV   := .venv
PY     := $(VENV)/bin/python
PIP    := $(VENV)/bin/pip

install:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --quiet --upgrade pip
	$(PIP) install --quiet .

install-dev:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --quiet --upgrade pip
	$(PIP) install --quiet -e ".[dev]"
	$(PY) -m pre_commit install

lint:
	$(VENV)/bin/ruff check src/

format:
	$(VENV)/bin/ruff format src/
	$(VENV)/bin/ruff check --fix src/

typecheck:
	$(VENV)/bin/mypy src/

# Default: offline suite only (network/ml markers excluded via pyproject addopts)
test:
	$(VENV)/bin/pytest -q

# Local ML smoke tests (mediapipe/dlib; needs the full install)
test-ml:
	$(VENV)/bin/pytest -q -m ml

# Live read-only checks against sortitoutsi.net; requires SITSI_COOKIE
test-live:
	@test -n "$$SITSI_COOKIE" || { echo "SITSI_COOKIE is not set"; exit 1; }
	$(VENV)/bin/pytest -q -m network

# GUI tests exactly as CI runs them (offscreen Qt platform)
test-gui:
	QT_QPA_PLATFORM=offscreen $(VENV)/bin/pytest -q tests/test_gui.py tests/test_gui_workers.py

coverage:
	$(VENV)/bin/pytest -q --cov=image_cropper --cov-report=term-missing

check: lint typecheck test

run:
	./pipeline.sh --skip-download

gui:
	$(VENV)/bin/image-cropper

# --- standalone app ---
# Lightweight double-clickable launcher .app wrapping the venv (macOS, instant)
app-lite:
	./scripts/make_launcher_app.sh $(VENV)

# Full self-contained PyInstaller bundle (~3 GB, slow; for distribution)
app:
	./build_binary.sh $(VENV)

# Copy the built app into /Applications (prefers the full bundle if present)
install-app:
	@if [ -d "dist/image-cropper.app" ]; then SRC="dist/image-cropper.app"; \
	elif [ -d "dist/Image Cropper.app" ]; then SRC="dist/Image Cropper.app"; \
	else echo "No app built yet — run 'make app-lite' or 'make app' first."; exit 1; fi; \
	rm -rf "/Applications/Image Cropper.app"; \
	cp -R "$$SRC" "/Applications/Image Cropper.app"; \
	echo "Installed: /Applications/Image Cropper.app"

# --- benchmark ---
# CI check: regenerate synthetic goldens, compare to committed baseline.json
benchmark:
	$(PY) benchmarks/create_golden.py
	$(PY) -m image_cropper.pipeline.benchmark benchmarks/golden/ --compare benchmarks/baseline.json

# After running the full pipeline on real images, promote results as new baseline.
# Usage: make benchmark-update INPUT=output/final/
benchmark-update:
	$(PY) -m image_cropper.pipeline.benchmark $(INPUT) --update-baseline benchmarks/baseline.json

# Regenerate committed synthetic goldens + baseline from scratch.
benchmark-generate:
	$(PY) benchmarks/create_golden.py

clean:
	rm -rf tmp_pipeline/ output/ build/ dist/ *.egg-info src/*.egg-info
