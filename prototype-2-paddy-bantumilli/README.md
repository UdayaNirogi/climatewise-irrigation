# Prototype 2 — Paddy Pump-Minutes Advisor (Bantumilli, Krishna District)

Can synthetic data train a model that tells a paddy farmer exactly how long to run
the pump today — or to skip because rain/canal water is coming? This prototype
builds that for flooded rice at **Bantumilli, Krishna district, Andhra Pradesh**
(coastal Krishna delta), and measures it honestly.

**How it works in one paragraph:** A daily field water balance tracks standing-water
(ponding) depth: rain + canal inflow + pumped water − crop evapotranspiration
(FAO-56) − percolation − runoff. An AWD-aware decision rule (pump when ponding falls
below a stage-specific trigger; defer if forecast rain or a scheduled canal release
covers the deficit; never defer at flowering) generates labels over 2,000 synthetic
farm-seasons whose weather is grounded in real 2019–2024 Open-Meteo/ERA5 data for the
Bantumilli area. Gradient-boosting models then learn to predict pump minutes from
features a real product could know — **without** a field sensor. Closed-loop
simulation compares ML advice against the continuous-flooding habit.

## One-click regeneration

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run_all.py
```

That single command regenerates **everything**: synthetic data
(`data/train.csv.gz`, `data/test.csv.gz`, `data/sample_1000.csv`), trained models
(`model_A.pkl`, `model_B.pkl`), evaluation (`results.json`), audit-log demo
(`logs/audit_log.jsonl`), the pytest harness (`test_results.json`), and the audit
report (`reports/audit_report.html` + `reports/audit_summary.md`).

## Results (actual run, seed 42)

| Metric | Model A (no sensor) | Model B (+ farmer-reported depth) |
|---|---|---|
| MAE, all days | **12.0 min** | 11.0 min |
| MAE, pump days only (mean pump day = 410 min) | 142 min | 131 min |
| Skip-vs-pump accuracy | **98.3%** | 98.5% |

MAE by season (Model A): kharif normal 3.0 min, kharif weak-monsoon 8.7,
rabi normal 15.9, rabi weak-monsoon 25.1. Kharif is rain-dominated (pump on ~1–3%
of days); rabi is where pumping decisions actually matter (6–9% of days).

Closed-loop pump-hours per season (means; full table in `results.json` / audit report):

| Policy | Kharif normal | Kharif weak monsoon | Rabi normal | Rabi weak monsoon |
|---|---|---|---|---|
| Habit: continuous flooding | 31.4 h | 61.6 h | 151.0 h | 155.7 h |
| Smart rule (AWD + forecast/canal aware) | 14.4 h | 27.0 h | 56.3 h | 77.3 h |
| AWD + perfect foresight (upper bound) | 14.6 h | 27.0 h | 56.3 h | 77.3 h |
| ML advice (Model A) | 12.5 h | 16.2 h | 39.5 h | 49.2 h |
| ML advice (Model B, + reported depth) | 12.6 h | 19.2 h | 43.2 h | 56.6 h |

Three findings worth noting: (1) most of the saving comes from **using canal water
instead of pumping** — the habit keeps the field full so canal inflow has nowhere to
go (rabi canal use 88 mm habit vs 562 mm smart); (2) forecast error costs almost
nothing (smart ≈ perfect foresight), because the trigger thresholds are forgiving;
(3) **ML advice over-saves by under-pumping** — 72% fewer rabi pump-hours than habit
but 8.6 mean stress days (17.7 in weak-monsoon rabi) vs 0.2 for the smart rule.
The rule, not raw ML, is the deployable core; see `PROJECT_REPORT.md` §6.

## Data

All synthetic data is committed — nothing used in training is missing:

| File | Rows (farm-days) | Farms | Size |
|---|---|---|---|
| `data/train.csv.gz` | 217,573 | 1,500 | 19.2 MB |
| `data/test.csv.gz` | 72,695 | 500 | 6.5 MB |
| `data/sample_1000.csv` | 1,000 | — | 0.33 MB |
| `data/openmeteo_bantumilli_2019_2024.json` | real ERA5 weather grounding | — | 0.09 MB |

Split is **by farm-season**, never by row. Test data includes the hidden true
ponding state (`storage_start/storage_end`) for analysis; it is never a model
feature (Model B sees only a noisy farmer-reported version, sd 15 mm).

## Tests

```bash
.venv/bin/python -m pytest tests/ -q
```

22 tests, all passing at last run (see `test_results.json`): water-balance mass
conservation and bounds, ET0 plausibility, decision-rule behaviour (skip on
rain/canal, flowering protection, maturity drainage), model-output sanity, data
schema, and extreme scenarios — flood/cyclone (skip + drainage warning), severe
drought with canal failure (survival irrigation within pump capacity), and a
15-day power outage (graceful handling, stress tracking, recovery advice).

## Observability

Every served prediction is appended to `logs/audit_log.jsonl` (timestamp, inputs,
model version/seed, output, latency). `audit.py` contains the serving path
(`serve_prediction`) and a demo that populates the log from held-out test requests.
Open `reports/audit_report.html` by double-clicking — self-contained, no server —
for requests over time, irrigate/skip breakdown, pump-minutes distribution, model
metrics, data summary, test results, and extreme-scenario outcomes.
`reports/audit_summary.md` is the markdown twin.

## Documentation

- [`docs/PROTOTYPE-2-PADDY-BANTUMILLI.md`](docs/PROTOTYPE-2-PADDY-BANTUMILLI.md) —
  flowcharts (Mermaid), technical flow, tech stack, **how to change things in
  future** (parameters, new crop/location, real weather swap, retraining),
  observability in production, future enhancements.
- [`PROJECT_REPORT.md`](PROJECT_REPORT.md) — complete project report: scope,
  functionality, data, results, test numbers, limitations, roadmap.

## Honest limits (short version)

Synthetic labels inherit simulator assumptions (percolation, canal reliability,
forecast skill, Kc values); ERA5 coastal temperature range had to be widened;
canal schedule adherence and farmer behaviour are unvalidated; no yield model, so
"stress days" is a proxy, not lost production. A pilot must calibrate percolation,
canal reliability, pump discharge vs water table, and reported-depth accuracy.
Full list in `PROJECT_REPORT.md`.
