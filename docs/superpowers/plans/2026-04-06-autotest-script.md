# Automated Test Script Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `scripts/run_tests.py` — a two-phase Python test runner that executes unit/integration tests then E2E smoke tests, generates HTML reports, and exits with a clear pass/fail result.

**Architecture:** Phase 1 runs all existing pytest tests (excluding `tests/test_e2e/`) with coverage. Phase 2 runs 5 E2E smoke tests using `httpx.AsyncClient(transport=ASGITransport(app=app))` — no real server or Redis needed. Both phases produce `pytest-html` reports under `reports/`. A top-level `scripts/run_tests.py` orchestrates both phases via `subprocess.run()` and prints a formatted summary.

**Tech Stack:** Python 3.10+, pytest, pytest-html, pytest-cov, pytest-asyncio, httpx, FastAPI ASGITransport

---

## File Map

| Action | Path | Responsibility |
|---|---|---|
| Create | `scripts/run_tests.py` | Two-phase runner: install deps, run phases, print summary, exit code |
| Create | `scripts/__init__.py` | Empty — makes scripts a package (not required but keeps linters happy) |
| Create | `tests/test_e2e/__init__.py` | Empty |
| Create | `tests/test_e2e/test_smoke.py` | 5 E2E smoke tests using ASGITransport |

---

### Task 1: Install pytest-html and create directory structure

**Files:**
- Create: `scripts/__init__.py`
- Create: `tests/test_e2e/__init__.py`

- [ ] **Step 1: Install pytest-html and pytest-cov**

```
cd C:\Users\xschen12\Desktop\ristretto && pip install pytest-html pytest-cov
```

Expected output includes: `Successfully installed pytest-html-...`

- [ ] **Step 2: Create empty init files**

Create `scripts/__init__.py` — empty file.

Create `tests/test_e2e/__init__.py` — empty file.

- [ ] **Step 3: Verify pytest-html works**

```
cd C:\Users\xschen12\Desktop\ristretto && python -m pytest tests/test_storage/test_db.py --html=reports/smoke-check.html -q
```

Expected: tests pass and `reports/smoke-check.html` is created.

- [ ] **Step 4: Commit**

```bash
git add scripts/__init__.py tests/test_e2e/__init__.py
git commit -m "chore: scaffold scripts/ and tests/test_e2e/ directories"
```

---

### Task 2: E2E smoke tests

**Files:**
- Create: `tests/test_e2e/test_smoke.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_e2e/test_smoke.py`:

```python
from __future__ import annotations

import json
import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, patch

from ristretto.api.main import app
from ristretto.core.storage.db import RistrettoDB


@pytest.fixture
async def db(tmp_path):
    dsn = f"sqlite+aiosqlite:///{tmp_path}/e2e_test.db"
    database = RistrettoDB(dsn)
    await database.init()
    return database


@pytest.fixture
def pr_payload():
    return {
        "action": "opened",
        "pull_request": {
            "number": 42,
            "additions": 500,
            "deletions": 100,
            "changed_files": 15,
        },
        "repository": {"full_name": "org/repo"},
    }


async def test_health():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


async def test_webhook_pr_opened_returns_score(pr_payload, db):
    with patch("ristretto.api.routers.webhook._get_db", return_value=db), \
         patch("ristretto.api.routers.webhook._get_arq_pool", return_value=None):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/webhook/github",
                content=json.dumps(pr_payload),
                headers={"x-github-event": "pull_request", "content-type": "application/json"},
            )
    assert resp.status_code == 200
    data = resp.json()
    assert "risk_score" in data
    assert "risk_level" in data
    assert data["risk_level"] in ("LOW", "MEDIUM", "HIGH")
    assert 0.0 <= data["risk_score"] <= 1.0
    assert "top_factors" in data
    assert "model_used" in data


async def test_webhook_non_pr_event_ignored():
    payload = {"ref": "refs/heads/main", "commits": []}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/webhook/github",
            content=json.dumps(payload),
            headers={"x-github-event": "push", "content-type": "application/json"},
        )
    assert resp.status_code == 200
    assert resp.json().get("ignored") is True


async def test_webhook_then_scores_readable(pr_payload, db):
    with patch("ristretto.api.routers.webhook._get_db", return_value=db), \
         patch("ristretto.api.routers.webhook._get_arq_pool", return_value=None), \
         patch("ristretto.api.routers.scores._get_db", return_value=db):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            await client.post(
                "/webhook/github",
                content=json.dumps(pr_payload),
                headers={"x-github-event": "pull_request", "content-type": "application/json"},
            )
            resp = await client.get("/scores/org%2Frepo/42?tenant_id=default")

    assert resp.status_code == 200
    data = resp.json()
    assert data["pr_number"] == 42
    assert len(data["scores"]) == 1
    assert 0.0 <= data["scores"][0]["score"] <= 1.0


async def test_reload_nonexistent_tenant():
    with patch("ristretto.api.main._registry") as mock_registry:
        from unittest.mock import MagicMock
        mock_registry.load_from_disk = MagicMock()
        mock_registry.get_model.return_value = None
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/reload/nonexistent_tenant_xyz")
    assert resp.status_code == 404
    assert resp.json()["code"] == 404
```

- [ ] **Step 2: Run to verify FAIL**

```
cd C:\Users\xschen12\Desktop\ristretto && python -m pytest tests/test_e2e/test_smoke.py -v
```

Expected: FAIL — `ModuleNotFoundError` or test collection errors (file exists but nothing implemented yet in some paths). At minimum, tests should be collected and some should fail due to missing patches or wrong behavior.

- [ ] **Step 3: Read `ristretto/api/routers/scores.py` to verify `_get_db` exists**

The scores router was updated in a previous task to have `_get_db`. Confirm it exists. If not, add it following the same pattern as `webhook.py`:

```python
_db: RistrettoDB | None = None

def _get_db() -> RistrettoDB:
    global _db
    if _db is None:
        _db = RistrettoDB(settings.database_url)
    return _db
```

And update `get_scores` to use `db = _get_db()` instead of the module-level `_db`.

- [ ] **Step 4: Run to verify PASS**

```
cd C:\Users\xschen12\Desktop\ristretto && python -m pytest tests/test_e2e/test_smoke.py -v
```

Expected: all 5 PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_e2e/test_smoke.py
git commit -m "feat: add E2E smoke tests using ASGITransport"
```

---

### Task 3: Main runner script `scripts/run_tests.py`

**Files:**
- Create: `scripts/run_tests.py`

- [ ] **Step 1: Verify the script does not exist yet**

```
cd C:\Users\xschen12\Desktop\ristretto && python -c "import scripts.run_tests" 2>&1
```

Expected: `ModuleNotFoundError` — script doesn't exist yet.

- [ ] **Step 2: Create `scripts/run_tests.py`**

```python
#!/usr/bin/env python3
"""Ristretto automated test runner — two-phase: unit/integration then E2E smoke."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
REPORTS = ROOT / "reports"


def _ensure_deps() -> None:
    pkgs = ["pytest-html", "pytest-cov"]
    for pkg in pkgs:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "show", pkg],
            capture_output=True,
        )
        if result.returncode != 0:
            print(f"  Installing {pkg}...")
            subprocess.run(
                [sys.executable, "-m", "pip", "install", pkg],
                check=True,
                capture_output=True,
            )


def _run_phase(label: str, args: list[str]) -> tuple[bool, float, str]:
    """Run pytest phase. Returns (passed, duration_secs, report_path)."""
    print(f"\n[{label}]")
    print("  Running tests...")
    start = time.monotonic()
    result = subprocess.run(
        [sys.executable, "-m", "pytest"] + args,
        cwd=ROOT,
    )
    duration = time.monotonic() - start
    passed = result.returncode == 0
    return passed, duration, args[args.index("--html") + 1] if "--html" in args else ""


def _banner(text: str) -> None:
    width = 42
    print("═" * width)
    print(f"  {text}")
    print("═" * width)


def main() -> None:
    REPORTS.mkdir(exist_ok=True)

    _banner("Ristretto Test Suite")

    _ensure_deps()

    # Phase 1: Unit + Integration
    phase1_args = [
        "tests/",
        "--ignore=tests/test_e2e",
        "-v",
        "--tb=short",
        f"--html={REPORTS / 'unit-report.html'}",
        "--self-contained-html",
        f"--cov=ristretto",
        "--cov-report=term-missing",
        f"--cov-report=html:{REPORTS / 'unit-coverage'}",
    ]
    p1_passed, p1_duration, _ = _run_phase("Phase 1: Unit & Integration Tests", phase1_args)

    p1_icon = "✓ PASSED" if p1_passed else "✗ FAILED"
    print(f"  {p1_icon}  ({p1_duration:.1f}s)")
    print(f"  Report: reports/unit-report.html")

    if not p1_passed:
        print()
        _banner("RESULT: FAILED ✗  (Phase 2 skipped)")
        sys.exit(1)

    # Phase 2: E2E Smoke
    phase2_args = [
        "tests/test_e2e/",
        "-v",
        "--tb=short",
        f"--html={REPORTS / 'e2e-report.html'}",
        "--self-contained-html",
    ]
    p2_passed, p2_duration, _ = _run_phase("Phase 2: E2E Smoke Tests", phase2_args)

    p2_icon = "✓ PASSED" if p2_passed else "✗ FAILED"
    print(f"  {p2_icon}  ({p2_duration:.1f}s)")
    print(f"  Report: reports/e2e-report.html")

    print()
    if p1_passed and p2_passed:
        _banner("RESULT: ALL PASSED ✓")
        sys.exit(0)
    else:
        _banner("RESULT: FAILED ✗")
        sys.exit(1)


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Run the script to verify full output**

```
cd C:\Users\xschen12\Desktop\ristretto && python scripts/run_tests.py
```

Expected:
```
══════════════════════════════════════════
  Ristretto Test Suite
══════════════════════════════════════════

[Phase 1: Unit & Integration Tests]
  Running tests...
  ... (pytest output) ...
  ✓ PASSED  (XX.Xs)
  Report: reports/unit-report.html

[Phase 2: E2E Smoke Tests]
  Running tests...
  ... (pytest output) ...
  ✓ PASSED  (X.Xs)
  Report: reports/e2e-report.html

══════════════════════════════════════════
  RESULT: ALL PASSED ✓
══════════════════════════════════════════
```

Exit code should be 0:
```
echo Exit code: %ERRORLEVEL%
```
Expected: `Exit code: 0`

- [ ] **Step 4: Verify HTML reports exist**

```
cd C:\Users\xschen12\Desktop\ristretto && python -c "from pathlib import Path; assert (Path('reports')/'unit-report.html').exists(); assert (Path('reports')/'e2e-report.html').exists(); print('Reports OK')"
```

Expected: `Reports OK`

- [ ] **Step 5: Commit**

```bash
git add scripts/run_tests.py reports/.gitkeep
git commit -m "feat: add automated two-phase test runner with HTML reports"
```

Note: create an empty `reports/.gitkeep` so the reports directory is tracked in git but its contents are ignored. Add `reports/*.html` and `reports/unit-coverage/` to `.gitignore`.

---

### Task 4: Update .gitignore for reports

**Files:**
- Modify: `.gitignore` (create if not present)

- [ ] **Step 1: Check current .gitignore**

```
cd C:\Users\xschen12\Desktop\ristretto && cat .gitignore
```

- [ ] **Step 2: Add reports entries**

Append to `.gitignore`:

```
# Test reports
reports/*.html
reports/unit-coverage/
reports/e2e-coverage/

# pytest / coverage artifacts
.coverage
htmlcov/
.pytest_cache/

# MLflow
mlruns/

# Models
models/

# DB
*.db
```

- [ ] **Step 3: Create reports/.gitkeep**

Create empty file `reports/.gitkeep`.

- [ ] **Step 4: Verify script still runs clean**

```
cd C:\Users\xschen12\Desktop\ristretto && python scripts/run_tests.py 2>&1 | tail -10
```

Expected: ends with `RESULT: ALL PASSED ✓`

- [ ] **Step 5: Commit**

```bash
git add .gitignore reports/.gitkeep
git commit -m "chore: add .gitignore entries for reports, coverage, mlruns, models"
```
