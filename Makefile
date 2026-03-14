# Copyright 2024 SD-SCADA Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

.PHONY: lint test test-cov format experiments plot clean install install-dev

PYTHON ?= python3
SRC_DIR := src
TEST_DIR := tests
SCRIPTS_DIR := scripts
NOTEBOOKS_DIR := notebooks
DATA_DIR := data
RESULTS_DIR := data/results

# ── Installation ────────────────────────────────────────────────────────────────

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

install-dev:
	$(PYTHON) -m pip install -r requirements-dev.txt
	$(PYTHON) -m pip install -e ".[dev]"
	pre-commit install

# ── Code Quality ────────────────────────────────────────────────────────────────

lint:
	$(PYTHON) -m pylint $(SRC_DIR) --rcfile=pyproject.toml
	$(PYTHON) -m mypy $(SRC_DIR) --config-file=pyproject.toml
	$(PYTHON) -m black --check $(SRC_DIR) $(TEST_DIR)
	$(PYTHON) -m isort --check-only $(SRC_DIR) $(TEST_DIR)

format:
	$(PYTHON) -m black $(SRC_DIR) $(TEST_DIR)
	$(PYTHON) -m isort $(SRC_DIR) $(TEST_DIR)

# ── Testing ─────────────────────────────────────────────────────────────────────

test:
	$(PYTHON) -m pytest $(TEST_DIR) -v --tb=short

test-cov:
	$(PYTHON) -m pytest $(TEST_DIR) -v --tb=short \
		--cov=$(SRC_DIR) \
		--cov-report=term-missing \
		--cov-report=html:htmlcov \
		--cov-fail-under=50

# ── Experiments ─────────────────────────────────────────────────────────────────

experiments:
	@echo "Running experiments..."
	@for script in $(SCRIPTS_DIR)/run_*.py; do \
		echo "Running $$script ..."; \
		$(PYTHON) $$script; \
	done
	@echo "All experiments complete. Results written to $(RESULTS_DIR)/"

# ── Plotting / Figures ──────────────────────────────────────────────────────────

plot:
	@echo "Generating figures..."
	@for nb in $(NOTEBOOKS_DIR)/*.ipynb; do \
		echo "Executing $$nb ..."; \
		jupyter nbconvert --to notebook --execute $$nb --output $$nb 2>/dev/null || true; \
	done
	@for script in $(SCRIPTS_DIR)/plot_*.py; do \
		echo "Running $$script ..."; \
		$(PYTHON) $$script; \
	done
	@echo "Figures written to $(NOTEBOOKS_DIR)/output/"

# ── Cleanup ─────────────────────────────────────────────────────────────────────

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf build/ dist/ htmlcov/ .coverage
	@echo "Cleaned build artifacts."
