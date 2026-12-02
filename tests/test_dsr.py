"""Runs the synthetic DSR checks in tests/dsr_checks.py."""
import subprocess
import sys

from conftest import ROOT


def test_dsr_synthetic_checks():
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "dsr_checks.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
