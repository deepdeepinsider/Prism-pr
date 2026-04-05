# Ristretto Automated Test Script Design
Date: 2026-04-06

## Goal

A single Python script (`scripts/run_tests.py`) that runs the full Ristretto test suite in two phases, generates HTML reports, and exits with a clear pass/fail result suitable for CI/CD integration.

---

## Architecture

### Two-Phase Execution

**Phase 1 — Unit & Integration Tests**
- Runs all existing tests under `tests/` except `tests/test_e2e/`
- Generates coverage report (terminal + HTML)
- If Phase 1 fails, Phase 2 is skipped and the script exits with code 1

**Phase 2 — E2E Smoke Tests**
- Runs only `tests/test_e2e/`
- Uses `httpx.AsyncClient(transport=ASGITransport(app=app))` — no real server, no Redis, no Docker required
- If Phase 2 fails, exits with code 1

Both phases produce individual HTML reports via `pytest-html`.

---

## File Structure

```
scripts/
  run_tests.py              # Main test runner script
tests/
  test_e2e/
    __init__.py             # Empty
    test_smoke.py           # 5 E2E smoke tests
reports/                    # Auto-created by script
  unit-report.html
  e2e-report.html
  unit-coverage/            # HTML coverage report
```

---

## Script Behavior (`scripts/run_tests.py`)

1. Auto-installs missing test dependencies: `pytest-html`, `coverage`, `pytest-cov`
2. Creates `reports/` directory if not present
3. Runs Phase 1 via `subprocess.run()` with real-time output (no buffering)
4. On Phase 1 failure: prints summary, exits with code 1
5. Runs Phase 2 via `subprocess.run()` with real-time output
6. Prints final summary table with pass/fail, count, duration, report path
7. Exits with code 0 (all pass) or 1 (any failure)

---

## Terminal Output Format

```
══════════════════════════════════════
  Ristretto Test Suite
══════════════════════════════════════
[Phase 1] Unit & Integration Tests
  Running tests...
  ✓ PASSED  90/90  (12.3s)
  Coverage: 87%
  Report: reports/unit-report.html

[Phase 2] E2E Smoke Tests
  Running tests...
  ✓ PASSED  5/5   (1.2s)
  Report: reports/e2e-report.html

══════════════════════════════════════
  RESULT: ALL PASSED ✓
══════════════════════════════════════
```

On failure:
```
[Phase 1] Unit & Integration Tests
  ✗ FAILED  87/90  (8.1s)
  See: reports/unit-report.html

══════════════════════════════════════
  RESULT: FAILED ✗  (Phase 2 skipped)
══════════════════════════════════════
```

---

## E2E Smoke Tests (`tests/test_e2e/test_smoke.py`)

All tests use `httpx.AsyncClient(transport=ASGITransport(app=app))` — in-process, no real server needed.

| Test | Endpoint | Validates |
|---|---|---|
| `test_health` | `GET /health` | Returns `{"status": "ok"}` |
| `test_webhook_pr_opened` | `POST /webhook/github` (PR opened) | Returns `risk_score`, `risk_level`, `top_factors`, `model_used` |
| `test_webhook_non_pr_ignored` | `POST /webhook/github` (push event) | Returns `{"ignored": true}` |
| `test_webhook_then_scores_readable` | `POST /webhook` then `GET /scores/org/repo/42` | Score written by webhook is retrievable |
| `test_reload_nonexistent_tenant` | `GET /reload/nonexistent` | Returns 404 with `{"code": 404}` |

**Isolation:** Each test patches `ristretto.api.routers.webhook._get_db` and `ristretto.api.routers.scores._get_db` to return a shared `RistrettoDB` instance backed by a `tmp_path` SQLite file (initialized via `await db.init()`). This gives each test a fresh isolated DB while still exercising real DB writes. `test_webhook_then_scores_readable` reuses the same DB instance across webhook POST and scores GET within a single test function.

---

## Error Handling

| Scenario | Behavior |
|---|---|
| `pytest-html` not installed | Script auto-installs via pip before running |
| Phase 1 fails | Print failure summary, skip Phase 2, exit 1 |
| Phase 2 fails | Print failure summary, exit 1 |
| `reports/` dir missing | Auto-created by script |
| Script run from wrong directory | Script resolves paths relative to its own location |

---

## Dependencies Added

- `pytest-html>=3.2` — HTML report generation
- `pytest-cov>=4` — coverage reporting (already in dev deps as `coverage[toml]`)

These are installed automatically by the script if missing; no `pyproject.toml` changes required.
