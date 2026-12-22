# Load .env (single source of truth for all config)
-include .env
export

# Bash for interactive prompts and bashisms in `init`
SHELL := /bin/bash

.DEFAULT_GOAL := help

.PHONY: help journal submission data install lint lint-tex format typecheck test test-cov security validate \
        bump pre-commit build clean worktree experiment

# Main checkout, also when make runs inside a linked worktree
REPO_ROOT := $(patsubst %/.git,%,$(shell git rev-parse --path-format=absolute --git-common-dir 2>/dev/null))
WORKTREES := $(REPO_ROOT).worktrees

help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-18s\033[0m %s\n", $$1, $$2}'

# ─── Install ──────────────────────────────────────────────

install: ## Install all dependencies and pre-commit hooks
	uv sync --all-groups
	uv run pre-commit install --install-hooks

worktree: ## New branch from the current HEAD (or BASE=<ref>) in its own worktree: make worktree NAME=<branch>
	@test -n "$(NAME)" || { echo "usage: make worktree NAME=<branch> [BASE=<ref>]"; exit 1; }
	git fetch -q origin
	git worktree add -b $(NAME) $(WORKTREES)/$(subst /,-,$(NAME)) $(or $(BASE),HEAD)
	@if [ -d $(REPO_ROOT)/data/external ]; then ln -s $(REPO_ROOT)/data/external $(WORKTREES)/$(subst /,-,$(NAME))/data/external; fi
	cd $(WORKTREES)/$(subst /,-,$(NAME)) && uv sync --all-groups
	@echo "Ready: cd $(WORKTREES)/$(subst /,-,$(NAME))   (remove later: git worktree remove <path>)"

# ─── Linting & Formatting ────────────────────────────────

lint: ## Run ruff linter (check only)
	uv run --group format ruff check .

LATEX_HOOKS := american-eg-ie unique-labels codespell doc-check-latex-cites doc-check-chktex

lint-tex: ## Run the LaTeX hooks (chktex, citation spacing, labels, spelling) on the manuscript
	@for id in $(LATEX_HOOKS); do uv run --group dev pre-commit run $$id --all-files || exit 1; done

format: ## Auto-fix formatting with ruff
	uv run --group format ruff format .
	uv run --group format ruff check --fix .

# ─── Type Checking ────────────────────────────────────────

typecheck: ## Run ty type checker
	uv run --group lint ty check . --ignore unresolved-import

# ─── Testing ──────────────────────────────────────────────

test: ## Run pytest (all tests)
	uv run --group test pytest

test-cov: ## Run pytest with coverage report
	uv run --group test pytest --cov=src --cov-report=term --cov-report=html --cov-report=xml

# ─── Security ─────────────────────────────────────────────

security: ## Run security scans (bandit + pip-audit)
	uv run --group security bandit -c pyproject.toml -r src/
	# Pillow's ImageMath integer overflow; no fixed release yet and nothing here imports PIL.
	# TODO(wadinger): drop the ignore once Pillow ships a fix (https://github.com/advisories/GHSA-rr9w-vmjp-9cg9)
	uv run --group security pip-audit --skip-editable --ignore-vuln CVE-2026-137940

# ─── Validation ───────────────────────────────────────────

validate: lint lint-tex typecheck test security ## Run all checks (lint + LaTeX + typecheck + test + security)
	@echo "All checks passed."

pre-commit: ## Run pre-commit hooks on all files
	uv run --group dev pre-commit run --all-files

# ─── Experiments ──────────────────────────────────────────

experiment: ## Run experiments/<EXP>.py with <EXP>.toml into results/<EXP>/<run>/: make experiment EXP=smoke
	@test -n "$(EXP)" || { echo "usage: make experiment EXP=<name>"; exit 1; }
	uv run python -m anomalydetection.experiment experiments/$(EXP).toml

# ─── Release ──────────────────────────────────────────────

# Raw Hill of Towie years behind two figures (baselines_t13, masking): 2020-2024 and 2016-2019; the last year of each.
HOT_DIR := $(REPO_ROOT)/data/external
HOT_DATA := $(HOT_DIR)/hill_of_towie/scada_2024.csv.gz $(HOT_DIR)/heldout_hot_2016/hill_of_towie/scada_2019.csv.gz

data: ## Download the Hill of Towie years two figures need (~0.6 GB, ~10 min per year; skips years already present)
	uv run python scripts/fetch_hill_of_towie.py --root $(HOT_DIR)
	uv run python scripts/fetch_hill_of_towie.py --years 2016 2017 2018 2019 --root $(HOT_DIR)/heldout_hot_2016

# A fixed date in the figure PDFs, so a rebuild leaves the committed files unchanged.
journal: export SOURCE_DATE_EPOCH := 1767225600
journal: ## Build the manuscript (the two raw-data figures are remade only if `make data` has run)
	uv run python paper/tables.py
	uv run python scripts/graphical_abstract.py
	uv run python scripts/fig_workload_ladder.py
	uv run python scripts/fig_rate_conversion.py
	@if [ "$(words $(wildcard $(HOT_DATA)))" = "2" ]; then \
		uv run python scripts/fig_baselines_t13.py && uv run python scripts/fig_masking.py; \
	else \
		echo "Hill of Towie data missing: keeping the committed baselines_t13 and masking figures (run make data)"; \
	fi
	uv run python scripts/fig_method_diagram.py
	uv run python scripts/fig_trigger_budget.py
	uv run python scripts/fig_symmetric.py
	uv run python scripts/fig_budget_forward.py
	uv run python scripts/fig_deficit_days.py
	latexmk -pdf -cd -interaction=nonstopmode -halt-on-error paper/journal/main.tex

submission: journal ## Journal uploads in paper/submission/: highlights, graphical abstract, flat LaTeX source and its PDF
	mkdir -p paper/submission
	sed -n '/\\begin{highlights}/,/\\end{highlights}/s/^\\item /- /p' paper/journal/highlights.tex \
		| sed 's/\\%/%/g' > paper/submission/highlights.txt
	# Renamed: the source folder's graphical_abstract.pdf would share its base name, which Elsevier rejects.
	cp paper/figures/graphical_abstract.pdf paper/submission/graphical_abstract_upload.pdf
	uv run python scripts/flat_source.py
	cd paper/submission/source && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex \
		&& cp main.pdf ../manuscript.pdf && latexmk -c main.tex && rm -f main.pdf main.spl

build: ## Build the package
	uv build

bump: ## Bump version and update changelog with commitizen
	uv run --group dev cz bump

# ─── Cleanup ──────────────────────────────────────────────

clean: ## Remove generated files and caches
	rm -rf .pytest_cache .ruff_cache htmlcov dist build .coverage .coverage.*
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name '*.egg-info' -exec rm -rf {} + 2>/dev/null || true
