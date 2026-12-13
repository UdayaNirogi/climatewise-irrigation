"""
Generate the audit report: reports/audit_report.html (self-contained, opens by
double-click, no server, no external assets) + reports/audit_summary.md.

Reads results.json, logs/audit_log.jsonl, test_results.json (if present).
Run: .venv/bin/python reports/generate_report.py   (from project root)
"""
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import simulate as sim


def svg_bars(labels, values, title, color="#2e7d32", width=520, height=180):
    if not values or max(values) == 0:
        return f"<p><em>{title}: no data</em></p>"
    vmax = max(values)
    bw = width / len(values)
    bars = []
    for i, (lab, v) in enumerate(zip(labels, values)):
        h = (height - 40) * v / vmax
        x, y = i * bw + 4, height - 25 - h
        bars.append(f'<rect x="{x:.0f}" y="{y:.0f}" width="{bw-8:.0f}" height="{h:.0f}" fill="{color}"/>'
                    f'<text x="{x+bw/2-4:.0f}" y="{height-8}" font-size="10" text-anchor="middle">{lab}</text>'
                    f'<text x="{x+bw/2-4:.0f}" y="{y-4:.0f}" font-size="10" text-anchor="middle">{v:g}</text>')
    return (f'<h3>{title}</h3><svg width="{width}" height="{height}" '
            f'style="background:#fafafa;border:1px solid #ddd">{"".join(bars)}</svg>')


def extreme_scenarios():
    """Run the three extreme scenarios; return outcome rows for the report."""
    def farm(**over):
        f = dict(soil="clay", percolation=1.5, acres=1.0, pump_lps=12.0,
                 canal_on=5, canal_off=5, canal_phase=0, canal_reliability=0.9,
                 canal_flow_mm=30.0, duration=135)
        f.update(over)
        return f

    def flat(n=160, start="2026-12-15"):
        dates = pd.date_range(start, periods=n, freq="D")
        return pd.DataFrame(dict(date=dates, rain=np.zeros(n), tmax=31.0, tmin=23.0,
                                 tmean=27.0, rh=78.0, u2=2.0, rad=19.0, et0=5.0,
                                 fc24=0.0, fc48=0.0))
    rows = []
    # flood/cyclone
    w = flat(start="2026-10-20"); w.loc[60:62, "rain"] = [150, 180, 120]
    df = sim.run_season(w, farm(), "kharif", "normal", sim.smart_policy,
                        np.random.default_rng(0))
    rows.append(dict(scenario="Flood/cyclone (450mm in 3 days)",
                     outcome=f"Pump minutes on flood days: {df.iloc[60:64].pump_minutes.sum():.0f} "
                             f"(must be 0); runoff {df.runoff_mm.sum():.0f}mm; "
                             f"max ponding {df.storage_end.max():.0f}mm (bund cap 150); "
                             "advice = skip + drainage warning"))
    # severe drought
    df = sim.run_season(flat(), farm(canal_reliability=0.0), "rabi", "weak_monsoon",
                        sim.smart_policy, np.random.default_rng(0))
    sens = df[df.stage.isin(["panicle_init", "flowering"])].stress.sum()
    rows.append(dict(scenario="Severe drought (rabi, no rain, canal failure)",
                     outcome=f"Survival pumping {df.pump_minutes.sum()/60:.0f} pump-hours/season, "
                             f"max {df.pump_minutes.max():.0f} min/day (cap 600); "
                             f"sensitive-stage stress days {sens}"))
    # power outage
    df = sim.run_season(flat(), farm(canal_reliability=0.0), "rabi", "normal",
                        sim.smart_policy, np.random.default_rng(0),
                        outage_days=set(range(80, 95)))
    base = sim.run_season(flat(), farm(canal_reliability=0.0), "rabi", "normal",
                          sim.smart_policy, np.random.default_rng(0))
    rows.append(dict(scenario="Power outage (15 days, panicle/flowering)",
                     outcome=f"Pumping during outage: {df.iloc[80:95].pump_minutes.sum():.0f} min; "
                             f"stress days {df.stress.sum()} vs {base.stress.sum()} without outage; "
                             f"recovery-day advice {df.iloc[95].advised_minutes:.0f} min"))
    return rows


def main():
    results = json.load(open("results.json"))
    audit = [json.loads(l) for l in open("logs/audit_log.jsonl", encoding="utf-8")] \
        if os.path.exists("logs/audit_log.jsonl") else []
    tests = json.load(open("test_results.json")) if os.path.exists("test_results.json") else None
    extremes = extreme_scenarios()

    decisions = Counter(a["output"]["decision"] for a in audit)
    minutes = [a["output"]["pump_minutes"] for a in audit]
    lat = [a["latency_ms"] for a in audit]
    # requests over time: bucket audit records in serving order (demo log is one burst)
    buckets = [sum(1 for _ in audit[i:i+10]) for i in range(0, len(audit), 10)]
    hist, edges = np.histogram(minutes, bins=[0, 1, 60, 120, 240, 400, 601])
    hist_labels = ["0 (skip)", "1-60", "61-120", "121-240", "241-400", "401-600"]

    mA, mB = results["model_A"], results["model_B"]
    data = results["data"]
    savings = results["savings_vs_habit"]

    def table(headers, rows):
        th = "".join(f"<th>{h}</th>" for h in headers)
        trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
        return f"<table><tr>{th}</tr>{trs}</table>"

    outcome_rows = []
    for policy, recs in results["outcomes"].items():
        for r in recs:
            outcome_rows.append([policy, r["season"], r["scenario"],
                                 f"{r['pump_hours']:.1f}", f"{r['pumped_mm']:.0f}",
                                 f"{r['canal_mm']:.0f}", f"{r['stress_days']:.1f}"])

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Paddy Bantumilli — Audit Report</title>
<style>
body{{font-family:system-ui,Arial,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;color:#222}}
table{{border-collapse:collapse;margin:1rem 0}}th,td{{border:1px solid #ccc;padding:4px 10px;text-align:left}}
th{{background:#e8f5e9}}h1{{color:#1b5e20}}h2{{color:#2e7d32;border-bottom:2px solid #c8e6c9}}
.kpi{{display:inline-block;background:#e8f5e9;border-radius:8px;padding:10px 16px;margin:4px}}
.kpi b{{font-size:1.3em;display:block}}
</style></head><body>
<h1>Paddy Pump-Minutes Advisor — Audit Report</h1>
<p>Prototype 2: paddy/rice at Bantumilli, Krishna district. Model
<code>{results['model_version']}</code>, data seed {results['data_seed']},
{results['n_seasons']} synthetic farm-seasons. Self-contained report — no server needed.</p>

<h2>Key numbers</h2>
<span class="kpi"><b>{mA['mae_minutes_all']:.1f} min</b>Model A MAE (all days)</span>
<span class="kpi"><b>{mA['skip_accuracy']*100:.1f}%</b>Model A skip accuracy</span>
<span class="kpi"><b>{savings['rabi']['ml_saving_pct']:.0f}%</b>rabi pump-hours saved vs habit (ML)</span>
<span class="kpi"><b>{savings['kharif']['ml_saving_pct']:.0f}%</b>kharif pump-hours saved vs habit (ML)</span>
<span class="kpi"><b>{len(audit)}</b>audit-log requests</span>
<span class="kpi"><b>{np.mean(lat):.2f} ms</b>mean serving latency</span>

<h2>Audit log activity</h2>
{svg_bars([str(i*10+1) for i in range(len(buckets))], buckets, "Requests over time (serving order, buckets of 10)")}
{svg_bars(list(decisions.keys()), list(decisions.values()), "Irrigate vs skip", color="#1565c0")}
{svg_bars(hist_labels, hist.tolist(), "Pump-minutes distribution (advised)", color="#6a1b9a")}
<p>Full structured log: <code>logs/audit_log.jsonl</code> (one JSON object per request:
timestamp, inputs, model version/seed, output, latency).</p>

<h2>Model metrics (held-out test farms)</h2>
{table(["Model", "MAE all days (min)", "MAE pump days (min)", "Skip accuracy"],
       [["A: realistic features", f"{mA['mae_minutes_all']:.1f}", f"{mA['mae_minutes_pump_days']:.1f}", f"{mA['skip_accuracy']*100:.1f}%"],
        ["B: + farmer-reported depth", f"{mB['mae_minutes_all']:.1f}", f"{mB['mae_minutes_pump_days']:.1f}", f"{mB['skip_accuracy']*100:.1f}%"]])}
<p>Test pump-day rate {mA['pump_day_rate_test']*100:.1f}%, mean advised minutes on pump days
{mA['mean_minutes_pump_day']:.0f}. MAE by season/scenario (Model A):
{'; '.join(f"{r['season']}/{r['scenario']}: {r['mae']:.1f} min" for r in results['mae_by_season_scenario'])}.</p>

<h2>Data summary</h2>
{table(["Split", "Rows (farm-days)", "Farms", "File", "Size"],
       [[k, f"{v['rows']:,}", v['farms'], v['file'], f"{v['size_bytes']/1e6:.2f} MB"]
        for k, v in data.items()])}
<p>Train/test split is by farm-season. Test file includes hidden true ponding state
(<code>storage_start/storage_end</code>) for analysis; it is never used as a model feature
(Model B uses only a noisy farmer-reported version).</p>

<h2>Closed-loop outcomes (per season, means over {results['n_closed_loop_farms']} test farms)</h2>
{table(["Policy", "Season", "Scenario", "Pump hours", "Pumped mm", "Canal mm", "Stress days"],
       outcome_rows)}

<h2>Test harness</h2>
<p>{(f"<b>{tests['passed']} passed, {tests['failed']} failed</b> (pytest, tests/ — water balance, ET0, decision rule, model sanity, data schema, extreme scenarios)." if tests else "Run <code>run_all.py</code> to execute the pytest harness and populate this section.")}</p>

<h2>Extreme scenarios</h2>
{table(["Scenario", "Outcome"], [[e["scenario"], e["outcome"]] for e in extremes])}

<h2>Sample farmer messages</h2>
{table(["Season", "Stage", "Pump min", "Message (EN)", "Message (Telugu)"],
       [[m["season"], m["stage"], m["pump_minutes"], m["message_en"], m["message_te"]]
        for m in results["sample_messages"]])}
</body></html>"""

    os.makedirs("reports", exist_ok=True)
    with open("reports/audit_report.html", "w", encoding="utf-8") as f:
        f.write(html)

    md = f"""# Audit summary — Paddy Bantumilli prototype

- Model: `{results['model_version']}`, data seed {results['data_seed']}, {results['n_seasons']} synthetic farm-seasons
- Model A: MAE {mA['mae_minutes_all']:.1f} min (all days), {mA['mae_minutes_pump_days']:.1f} min (pump days), skip accuracy {mA['skip_accuracy']*100:.1f}%
- Model B (+ farmer-reported depth): MAE {mB['mae_minutes_all']:.1f} min, skip accuracy {mB['skip_accuracy']*100:.1f}%
- Pump-hours saved vs continuous-flooding habit (ML advice): kharif {savings['kharif']['ml_saving_pct']:.0f}%, rabi {savings['rabi']['ml_saving_pct']:.0f}%
- Audit log: {len(audit)} requests ({decisions.get('irrigate',0)} irrigate / {decisions.get('skip',0)} skip), mean latency {np.mean(lat):.2f} ms — `logs/audit_log.jsonl`
- Data: train {data['train']['rows']:,} rows / {data['train']['farms']} farms ({data['train']['size_bytes']/1e6:.2f} MB gz), test {data['test']['rows']:,} rows / {data['test']['farms']} farms ({data['test']['size_bytes']/1e6:.2f} MB gz)
- Tests: {(f"{tests['passed']} passed, {tests['failed']} failed" if tests else "not run yet — use run_all.py")}
- Extreme scenarios: """ + "; ".join(f"{e['scenario']}: {e['outcome']}" for e in extremes) + """
- Full report: `reports/audit_report.html` (double-click to open, no server needed)
"""
    with open("reports/audit_summary.md", "w", encoding="utf-8") as f:
        f.write(md)
    print("Wrote reports/audit_report.html and reports/audit_summary.md")


if __name__ == "__main__":
    main()
