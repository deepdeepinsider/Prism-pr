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
    print("=" * width)
    print(f"  {text}")
    print("=" * width)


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
        "--cov=ristretto",
        "--cov-report=term-missing",
        f"--cov-report=html:{REPORTS / 'unit-coverage'}",
    ]
    p1_passed, p1_duration, _ = _run_phase("Phase 1: Unit & Integration Tests", phase1_args)

    p1_icon = "PASSED" if p1_passed else "FAILED"
    print(f"  {p1_icon}  ({p1_duration:.1f}s)")
    print(f"  Report: reports/unit-report.html")

    if not p1_passed:
        print()
        _banner("RESULT: FAILED (Phase 2 skipped)")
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

    p2_icon = "PASSED" if p2_passed else "FAILED"
    print(f"  {p2_icon}  ({p2_duration:.1f}s)")
    print(f"  Report: reports/e2e-report.html")

    print()
    if p1_passed and p2_passed:
        _banner("RESULT: ALL PASSED")
        sys.exit(0)
    else:
        _banner("RESULT: FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
