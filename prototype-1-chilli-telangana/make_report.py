"""Generate self-contained audit report: reports/audit_report.html
(double-click to open, no server) + reports/audit_summary.md."""
import collections
import json
import os

BASE = os.path.dirname(os.path.abspath(__file__))


def load_log():
    path = os.path.join(BASE, "logs", "audit_log.jsonl")
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def bars(counter, title):
    if not counter:
        return f"<h3>{title}</h3><p>No data.</p>"
    mx = max(counter.values())
    rows = "".join(
        f'<tr><td>{k}</td><td><div style="background:#2e7d32;height:16px;'
        f'width:{int(320*v/mx)}px"></div></td><td>{v}</td></tr>'
        for k, v in counter.most_common())
    return f"<h3>{title}</h3><table>{rows}</table>"


def main():
    recs = load_log()
    actions = collections.Counter(r["output"]["action"] for r in recs)
    models = collections.Counter(r.get("model_name") or "unknown" for r in recs)
    reports = collections.Counter(
        {0: "dry", 1: "moist", 2: "wet"}.get(r.get("farmer_report"), "none")
        for r in recs)
    minutes = [r["output"]["minutes"] for r in recs]
    buckets = collections.Counter(
        "0 (skip)" if m == 0 else "1-60" if m <= 60 else
        "61-180" if m <= 180 else "181-360" if m <= 360 else "360+"
        for m in minutes)
    lat = [r["latency_ms"] for r in recs]
    by_day = collections.Counter(r["timestamp"][:10] for r in recs)

    def read(p):
        p = os.path.join(BASE, p)
        return open(p).read() if os.path.exists(p) else "(not generated yet)"

    results = read("results_summary.md")
    tests = read("reports/test_results.txt")
    data_files = []
    ddir = os.path.join(BASE, "data")
    if os.path.isdir(ddir):
        for fn in sorted(os.listdir(ddir)):
            data_files.append(f"{fn}: {os.path.getsize(os.path.join(ddir, fn))/1e6:.2f} MB")

    summary_md = f"""# Audit summary

- Requests logged: {len(recs)}
- Served by model: {dict(models)}
- Farmer reports: {dict(reports)}
- Actions: {dict(actions)}
- Pump-minutes: mean {sum(minutes)/max(len(minutes),1):.0f}, max {max(minutes) if minutes else 0:.0f}
- Latency ms: mean {sum(lat)/max(len(lat),1):.1f}, max {max(lat) if lat else 0:.1f}
- Data files: {'; '.join(data_files)}

## Model metrics & rollout
{results}

## Test harness
```
{tests}
```
"""
    os.makedirs(os.path.join(BASE, "reports"), exist_ok=True)
    open(os.path.join(BASE, "reports", "audit_summary.md"), "w").write(summary_md)

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>ClimateWise Pump-Minutes — Audit Report</title>
<style>body{{font-family:system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem}}
table{{border-collapse:collapse}}td{{padding:2px 8px}}pre{{background:#f4f4f4;padding:1rem;overflow:auto}}
.card{{background:#eef6ee;border-radius:8px;padding:1rem;margin:1rem 0}}</style></head><body>
<h1>ClimateWise Pump-Minutes — Audit Report</h1>
<div class="card"><b>Requests logged:</b> {len(recs)} &nbsp;|&nbsp;
<b>Mean pump minutes:</b> {sum(minutes)/max(len(minutes),1):.0f} &nbsp;|&nbsp;
<b>Mean latency:</b> {sum(lat)/max(len(lat),1):.1f} ms</div>
{bars(by_day, "Requests over time (by day)")}
{bars(actions, "Advice breakdown (irrigate / skip / extremes)")}
{bars(models, "Requests by model (A / B / A fallback)")}
{bars(reports, "Farmer feel-test reports (Model B input)")}
{bars(buckets, "Pump-minutes distribution")}
<h3>Data files</h3><pre>{chr(10).join(data_files)}</pre>
<h3>Model metrics, rollout, extreme scenarios</h3><pre>{results}</pre>
<h3>Test harness results</h3><pre>{tests}</pre>
<p>Raw audit log: <code>logs/audit_log.jsonl</code> (one JSON record per request:
timestamp, inputs, model version, output, latency).</p>
</body></html>"""
    open(os.path.join(BASE, "reports", "audit_report.html"), "w").write(html)
    print(f"wrote reports/audit_report.html + audit_summary.md ({len(recs)} requests)")


if __name__ == "__main__":
    main()
