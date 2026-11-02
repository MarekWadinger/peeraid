# Load .env (single source of truth for all config)
-include .env
export

# Bash for interactive prompts and bashisms in `init`
SHELL := /bin/bash

.DEFAULT_GOAL := help

.PHONY: help paper journal install lint format typecheck test test-cov security validate \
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

worktree: ## New branch from origin/main in its own worktree: make worktree NAME=<branch>
	@test -n "$(NAME)" || { echo "usage: make worktree NAME=<branch>"; exit 1; }
	git fetch -q origin
	git worktree add -b $(NAME) $(WORKTREES)/$(subst /,-,$(NAME)) origin/main
	cd $(WORKTREES)/$(subst /,-,$(NAME)) && uv sync --all-groups
	@echo "Ready: cd $(WORKTREES)/$(subst /,-,$(NAME))   (remove later: git worktree remove <path>)"

# ─── Linting & Formatting ────────────────────────────────

lint: ## Run ruff linter (check only)
	uv run --group format ruff check .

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
	uv run --group security pip-audit --skip-editable

# ─── Validation ───────────────────────────────────────────

validate: lint typecheck test security ## Run all checks (lint + typecheck + test + security)
	@echo "All checks passed."

pre-commit: ## Run pre-commit hooks on all files
	uv run --group dev pre-commit run --all-files

# ─── Experiments ──────────────────────────────────────────

experiment: ## Run experiments/<EXP>.py with <EXP>.toml into results/<EXP>/<run>/: make experiment EXP=smoke
	@test -n "$(EXP)" || { echo "usage: make experiment EXP=<name>"; exit 1; }
	uv run python -m anomalydetection.experiment experiments/$(EXP).toml

# ─── Release ──────────────────────────────────────────────

paper: ## Build the dropped SAFEPROCESS draft
	uv run python paper/tables.py
	latexmk -pdf -cd -interaction=nonstopmode -halt-on-error paper/main.tex

journal: ## Build the CEP manuscript
	uv run python paper/tables.py
	uv run python scripts/graphical_abstract.py
	uv run python scripts/fig_workload_ladder.py
	uv run python scripts/fig_forest.py
	uv run python scripts/fig_pv_types.py
	uv run python scripts/fig_rate_conversion.py
	uv run python scripts/fig_baselines_t13.py
	uv run python scripts/fig_masking.py
	uv run python scripts/fig_method_diagram.py
	uv run python scripts/fig_protocol_diagram.py
	uv run python scripts/fig_operating_curve.py
	uv run python scripts/fig_case_timeline.py
	uv run python scripts/fig_trigger_budget.py
	uv run python scripts/fig_symmetric.py
	uv run python scripts/fig_budget_forward.py
	uv run python scripts/fig_deficit_days.py
	latexmk -pdf -cd -interaction=nonstopmode -halt-on-error paper/journal/main.tex

build: ## Build the package
	uv build

bump: ## Bump version and update changelog with commitizen
	uv run --group dev cz bump

# ─── Cleanup ──────────────────────────────────────────────

clean: ## Remove generated files and caches
	rm -rf .pytest_cache .ruff_cache htmlcov dist build .coverage .coverage.*
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name '*.egg-info' -exec rm -rf {} + 2>/dev/null || true
