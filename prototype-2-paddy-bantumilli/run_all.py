"""
ONE-CLICK REGENERATION for Prototype 2 (paddy, Bantumilli).

    .venv/bin/python run_all.py

Regenerates everything end-to-end:
  1. Synthetic data (data/train.csv.gz, data/test.csv.gz, data/sample_1000.csv)
  2. Model training + closed-loop evaluation (results.json, model_A/B.pkl)
  3. Audit-log demo (logs/audit_log.jsonl)
  4. Test harness (pytest tests/ -> test_results.json)
  5. Audit report (reports/audit_report.html + reports/audit_summary.md)

First-time setup:
    python3 -m venv .venv
    .venv/bin/pip install numpy pandas scikit-learn joblib pytest
"""

import os as _os
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "2")  # avoid thread thrashing on small VMs
import json
import re
import subprocess
import sys
import time


def step(name, fn):
    print(f"\n{'='*70}\nSTEP: {name}\n{'='*70}")
    t0 = time.time()
    out = fn()
    print(f"[{name} done in {time.time()-t0:.0f}s]")
    return out


def run_tests():
    proc = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q"],
                          capture_output=True, text=True)
    print(proc.stdout[-2000:])
    if proc.returncode not in (0, 1):
        print(proc.stderr[-2000:])
    m = re.search(r"(\d+) passed", proc.stdout)
    f = re.search(r"(\d+) failed", proc.stdout)
    results = dict(passed=int(m.group(1)) if m else 0,
                   failed=int(f.group(1)) if f else 0)
    with open("test_results.json", "w") as fh:
        json.dump(results, fh, indent=2)
    return results


def main():
    import train_model
    import audit
    sys.path.insert(0, "reports")
    import generate_report

    step("1-2. Generate synthetic data + train + evaluate", train_model.main)
    step("3. Audit-log demo", audit.demo)
    tests = step("4. Test harness (pytest)", run_tests)
    step("5. Audit report (HTML + markdown)", generate_report.main)
    print(f"\nALL DONE. Tests: {tests['passed']} passed, {tests['failed']} failed.")
    print("Open reports/audit_report.html in a browser (double-click, no server).")


if __name__ == "__main__":
    main()
