"""One-click regeneration: data -> train -> evaluate -> tests ->
audit demo -> report. Usage: .venv/bin/python run_all.py  (or `make all`)"""
import os
import subprocess
import sys

PY = sys.executable
os.chdir(os.path.dirname(os.path.abspath(__file__)))


def run(cmd, **kw):
    print("\n==>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


if __name__ == "__main__":
    run([PY, "train_model.py"])                      # data + model + results
    os.makedirs("reports", exist_ok=True)
    with open("reports/test_results.txt", "w") as fh:
        subprocess.run([PY, "-m", "pytest", "tests/", "-q"],
                       stdout=fh, stderr=subprocess.STDOUT)
    print(open("reports/test_results.txt").read())
    if os.path.exists("logs/audit_log.jsonl"):
        os.remove("logs/audit_log.jsonl")            # fresh demo log
    run([PY, "demo_audit.py"])                       # populate audit log
    run([PY, "make_report.py"])                      # HTML + MD report
    print("\nDone. Open reports/audit_report.html in a browser.")
