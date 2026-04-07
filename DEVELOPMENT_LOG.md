# Ristretto Development Log

## Project Overview
Ristretto is a PR risk scoring service built with FastAPI, featuring ML-based risk assessment, background mining workers, and automated testing infrastructure.

## Development Timeline

### 2026-04-06: Core Architecture Completion

**Phase 1: Database & Background Jobs**
- Added `RistrettoDB.upsert_pr_score()` for persisting webhook scores
- Integrated ARQ (async Redis queue) for background job enqueueing
- Modified webhook endpoint to persist scores and enqueue mining tasks
- Commits: Database persistence + ARQ integration

**Phase 2: PyDriller Mining Worker**
- Implemented full `mining_worker.py` with PyDriller Repository integration
- Added commit feature extraction: `_extract_from_commit()` with bug-fix detection
- Integrated SZZ labeling for bug-inducing commit identification
- Worker stores samples to DB and feeds model registry
- Commits: Full mining worker implementation

**Phase 3: MLflow Integration**
- Wrapped `XGBoostTrainer.fit()` with `mlflow.start_run(nested=True)`
- Logged hyperparameters, logloss metric, and model artifacts
- Registered models to MLflow registry with tenant_id tagging
- Commits: MLflow experiment tracking

**Phase 4: Model Persistence & Hot-Reload**
- Added disk persistence to `ModelRegistry`: saves models to `./models/{tenant_id}/`
- Implemented `load_from_disk(tenant_id)` and `scan_and_load_all()` for startup
- Added `GET /reload/{tenant_id}` endpoint for hot-reloading models
- Integrated into FastAPI lifespan: DB init + model scan on startup
- Commits: Model disk persistence + hot-reload endpoint

**Bug Fixes (Pre-existing Test Failures)**
- `git_miner.py`: Fixed MagicMock interference with `hasattr(commit, "modifications")` check
- `szz_labeler.py`: Changed BUG_PATTERNS from `\bfix\b` to `fix\w*` to match "Fixed"
- `heuristic.py`: Adjusted author_experience weight from -0.20 to -0.30
- Result: 90 tests passing (all unit/integration)

### 2026-04-06: Automated Test Infrastructure

**Design Phase**
- Created `docs/superpowers/specs/2026-04-06-autotest-design.md`
- Designed two-phase test strategy: CI/CD regression + E2E smoke tests
- Chose httpx ASGITransport for in-process E2E testing (no real server)
- Planned HTML reports via pytest-html

**Implementation (4 Tasks)**

**Task 1: Dependencies & Scaffolding**
- Installed `pytest-html` and `pytest-asyncio`
- Created `scripts/__init__.py` and `tests/test_e2e/__init__.py`
- Commit: `247af80`

**Task 2: E2E Smoke Tests**
- Created `tests/test_e2e/test_smoke.py` with 5 tests:
  1. `test_health` — GET /health → `{"status": "ok"}`
  2. `test_webhook_pr_opened_returns_score` — POST webhook → risk_score/level/factors/model_used
  3. `test_webhook_non_pr_event_ignored` — push event → `{"ignored": True}`
  4. `test_webhook_then_scores_readable` — write via webhook then read via GET /scores
  5. `test_reload_nonexistent_tenant` — GET /reload/nonexistent → 404
- Used `AsyncClient(transport=ASGITransport(app=app))` for in-process testing
- Patched `_get_db` to use real SQLite fixture (tmp_path)
- All 5 tests pass
- Commit: `c089a74`

**Task 3: Two-Phase Test Runner**
- Created `scripts/run_tests.py`:
  - Phase 1: Unit/integration tests (90 tests) with coverage
  - Phase 2: E2E smoke tests (5 tests)
  - Auto-installs pytest-html and pytest-cov if missing
  - Generates HTML reports: `reports/unit-report.html` and `reports/e2e-report.html`
  - Exit code 0 if all pass, 1 if any fail
  - Skips Phase 2 if Phase 1 fails
- Commit: `1c281f0`

**Task 4: Git Ignore & Reports Directory**
- Updated `.gitignore` with entries for reports, coverage, mlruns, models
- Created `reports/.gitkeep` to track directory
- Commit: `e555bc2`

## Final State

**Test Coverage**
- 90 unit/integration tests (all passing)
- 5 E2E smoke tests (all passing)
- Total: 95 tests

**Key Files**
- `ristretto/api/main.py` — FastAPI app with lifespan, health, reload endpoints
- `ristretto/api/routers/webhook.py` — GitHub webhook handler with DB persistence + ARQ
- `ristretto/api/routers/scores.py` — Score retrieval endpoint
- `ristretto/core/model/registry.py` — Model registry with disk persistence
- `ristretto/core/model/trainer.py` — XGBoost trainer with MLflow integration
- `ristretto/workers/mining_worker.py` — PyDriller-based mining worker
- `scripts/run_tests.py` — Automated two-phase test runner
- `tests/test_e2e/test_smoke.py` — E2E smoke tests

**Running Tests**
```bash
# Full automated suite (both phases + HTML reports)
python scripts/run_tests.py

# Unit/integration only
pytest tests/ --ignore=tests/test_e2e -v

# E2E only
pytest tests/test_e2e/ -v
```

**Architecture Highlights**
- FastAPI with lifespan context manager for startup/shutdown
- ARQ for async background job processing
- PyDriller for git commit mining
- SZZ algorithm for bug-inducing commit labeling
- XGBoost + SHAP for ML-based risk scoring
- MLflow for experiment tracking and model registry
- Per-tenant model registry with disk persistence
- httpx ASGITransport for in-process E2E testing

## Development Principles
- TDD (Red/Green) throughout
- Subagent-driven development with two-stage review (spec compliance + code quality)
- No placeholders in plans or code
- Frequent commits with clear messages
