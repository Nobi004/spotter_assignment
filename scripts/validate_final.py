"""End-to-end validation script for final submission artifacts.

Runs the complete reproduction workflow from a clean environment and
records actual commands, exit codes, and results.

Usage:

    python scripts/validate_final.py

Exit code 0 = all checks pass; non-zero = a check failed.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str], label: str) -> int:
    """Run a command, print its output, return the exit code."""
    print(f"\n{'=' * 60}")
    print(f"RUN: {label}")
    print(f"CMD: {' '.join(cmd)}")
    print(f"{'=' * 60}")
    result = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr, file=sys.stderr)
    print(f"EXIT CODE: {result.returncode}")
    return result.returncode


def main() -> int:
    failures = 0

    # 1. Install dependencies
    rc = run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        "Install dependencies",
    )
    if rc != 0:
        failures += 1
        print("FAIL: dependency installation")

    # 2. Validate data
    rc = run(
        [sys.executable, "scripts/validate_data.py"],
        "Validate assessment data",
    )
    if rc != 0:
        failures += 1
        print("FAIL: data validation")

    # 3. Run test suite
    rc = run(
        [sys.executable, "-m", "pytest", "tests", "-q"],
        "Run test suite",
    )
    if rc != 0:
        failures += 1
        print("FAIL: test suite")

    # 4. Run model comparison
    rc = run(
        [sys.executable, "scripts/compare_models.py"],
        "Run model comparison",
    )
    if rc != 0:
        failures += 1
        print("FAIL: model comparison")

    # 5. Final inference
    rc = run(
        [sys.executable, "scripts/run_inference.py"],
        "Run final inference",
    )
    if rc != 0:
        failures += 1
        print("FAIL: final inference")

    # 6. Validate against scorer
    rc = run(
        [sys.executable, "score.py",
         "--predictions", "validation_predictions.csv",
         "--december-predictions", "reports/december_predictions.csv"],
        "Validate artifacts with score.py",
    )
    if rc != 0:
        failures += 1
        print("FAIL: scorer validation")

    # 7. Generate report
    rc = run(
        [sys.executable, "scripts/make_report.py"],
        "Generate report",
    )
    if rc != 0:
        failures += 1
        print("FAIL: report generation")

    print(f"\n{'=' * 60}")
    if failures == 0:
        print("ALL CHECKS PASSED")
    else:
        print(f"{failures} CHECK(S) FAILED")
    print(f"{'=' * 60}")

    return failures


if __name__ == "__main__":
    sys.exit(main())
