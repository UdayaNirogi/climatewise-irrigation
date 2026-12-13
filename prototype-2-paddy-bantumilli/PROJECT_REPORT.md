# Project Report — Prototype 2: Paddy Pump-Minutes Advisor, Bantumilli

*ClimateWise irrigation advisory concept. Companion: Prototype 1 (chilli, Telangana).
All numbers below are from actual runs of this code (data seed 42); nothing is estimated
or invented. Regenerate everything with one command: `.venv/bin/python run_all.py`.*

## 1. What this prototype is and the problem it addresses

South Indian paddy farmers facing El Niño-weakened monsoons must decide, every day,
whether to run a borewell pump and for how long, alongside canal water that arrives
on a release schedule. Irrigating by habit (continuous flooding) wastes pump hours,
electricity/diesel, and groundwater; under-irrigating at flowering costs yield.

This prototype tests a specific product idea for **paddy/rice at Bantumilli, Krishna
district, Andhra Pradesh** (coastal Krishna delta): a daily advisory that answers in
farmer units — *"run pump 50 minutes today"* or *"skip today, canal water/rain is
coming"* — in English and Telugu. It asks whether **synthetic data**, generated from
crop-water physics, can train a model to make that prediction without a sensor in
the field.

**Headline finding:** the physics/rule layer works very well in simulation
(55–59% fewer pump-hours than continuous flooding, ~0 stress days). The ML layer
learns the rule reasonably (98.3% skip accuracy) but **under-pumps in closed loop**,
trading water savings for crop stress (up to 17.7 stress days/season in rabi
weak-monsoon). As built, the rule — not the raw ML model — is the deployable core;
ML needs safety constraints before it advises farmers. Details in §6.

## 2. Scope

**In scope**
- Daily pump/skip + pump-minutes advisory for flooded paddy, kharif and rabi,
  normal and weak-monsoon (El Niño-like) scenarios.
- Ponding-depth water balance with canal supply on a release schedule + borewell pump.
- Alternate wetting and drying (AWD) thresholds by crop stage; flowering protection.
- Synthetic data generation grounded in real Bantumilli-area weather (2019–2024).
- ML prediction from realistic features (no field sensor), plus a variant using a
  noisy farmer-reported water depth.
- Closed-loop evaluation vs habit and perfect-foresight baselines.
- Farmer messages (EN/Telugu), audit log + report, test harness incl. extreme
  scenarios (flood/cyclone, drought/canal failure, 15-day power outage).

**Out of scope**
- Real farmer deployment, WhatsApp/IVR delivery, payments, user accounts.
- Yield prediction and crop-price/inflation forecasting (the platform-data idea;
  this prototype only generates the kind of daily data such a layer would need).
- Salinity management (relevant near the coast), nutrient/pest advisory,
  drainage-network capacity, multi-plot water allocation.
- Validation against real field data — no pilot has been run; all accuracy claims
  are *within-simulation*.

## 3. What is functional today

| Feature | Status |
|---|---|
| Stochastic weather generator grounded in Open-Meteo ERA5 (2019–2024, 16.06°N 81.39°E), incl. cyclone events + forecast-error model | ✅ Working |
| FAO-56 Penman-Monteith ET0 | ✅ Working |
| Ponding water-balance simulator (rain + canal + pump − ETc − percolation − runoff), 7 crop stages | ✅ Working |
| Canal rotation schedule with reliability (farmer knows schedule, delivery can fail) | ✅ Working |
| AWD-aware smart decision rule (labels + deployable policy) | ✅ Working |
| Synthetic dataset: 2,000 farm-seasons, all data saved (train/test/sample) | ✅ Working |
| ML models A (no sensor) and B (+ farmer-reported depth), split by farm-season | ✅ Working |
| Closed-loop evaluation: habit vs smart rule vs perfect foresight vs ML A/B | ✅ Working |
| Farmer messages EN + Telugu, incl. flood/drainage, drought, outage/recovery | ✅ Working |
| Audit log (JSONL) for every served request + demo (60 requests) | ✅ Working |
| Self-contained HTML audit report + markdown summary | ✅ Working |
| Pytest harness incl. extreme scenarios (22 tests) | ✅ Passing |
| One-command regeneration (`run_all.py`) | ✅ Working |
| Real weather ingestion (IMD/live forecast) | ❌ Documented swap-in point only |
| Delivery channel (WhatsApp/IVR/app), farmer onboarding | ❌ Not built |
| Yield/price forecasting layer | ❌ Not built (future) |

## 4. Architecture and tech stack

Flow: real weather statistics → stochastic weather generator → FAO-56 ET0 →
ponding water balance → canal/pump decision rule → labelled synthetic dataset →
gradient-boosting models → prediction → farmer message; every served request is
audit-logged. Full Mermaid flowcharts and component table:
[`docs/PROTOTYPE-2-PADDY-BANTUMILLI.md`](docs/PROTOTYPE-2-PADDY-BANTUMILLI.md).

| Item | Detail |
|---|---|
| Language | Python 3.12.3 |
| Libraries | numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, joblib, pytest 9.2.0 (project `.venv`; `requirements.txt`) |
| Data source | Open-Meteo archive API (ERA5), no key; raw JSON in `data/` |
| ML | HistGradientBoosting classifier (pump/skip) + regressor (minutes) |
| Key files | `simulate.py` (physics + policies + messages), `train_model.py` (data/train/evaluate), `audit.py` (serving + audit log), `reports/generate_report.py`, `run_all.py` (one-click), `tests/` |

## 5. Data used

**Generation method.** Monthly weather statistics (wet-day probability, wet-day rain
amount, radiation, humidity, wind, temperature) computed from Open-Meteo ERA5 daily
data 2019–2024 at 16.06°N, 81.39°E (annual rainfall in that record: 868–1,942 mm).
A Markov rain chain (observed persistence P(wet|wet)=0.74) + gamma rain amounts +
Oct–Nov cyclone-like events generate daily weather; 24h/48h forecasts add
multiplicative error, false alarms, and missed heavy rain. Weak-monsoon scenario:
Jun–Sep wet-day probability ×0.72, amounts ×0.80, scarcer canal. Farms vary by soil
(percolation 1.5/2.5/4.0 mm/day), plot 0.5–3 acres, pump 8–20 L/s (derating late
season), canal rotation/reliability, variety duration 120–150 days. Labels come from
the AWD-aware smart rule. ERA5's coastal diurnal temperature range (~1.5 °C) is
unrealistically damped, so tmax/tmin were widened around observed means — documented
assumption.

**Sizes (all committed, nothing withheld):**

| Split | Rows (farm-days) | Farms | File | Size |
|---|---|---|---|---|
| Train | 217,573 | 1,500 | `data/train.csv.gz` | 19.2 MB |
| Test (held-out) | 72,695 | 500 | `data/test.csv.gz` | 6.5 MB |
| Sample | 1,000 | — | `data/sample_1000.csv` | 0.33 MB |

Split is by farm-season. Test data includes hidden true ponding state
(`storage_start/storage_end`) — the "unexposed" ground truth, never used as a feature.

**Key distributions (test set):** pump advised on 4.2% of days; mean advised minutes
on pump days 410 (cap 600/day). Season rainfall in simulation: kharif normal
~1,118 mm, kharif weak-monsoon ~740 mm, rabi ~106–130 mm — rabi is the
irrigation-dependent season.

## 6. Model and results

**Algorithm.** HistGradientBoosting classifier (pump vs skip) + regressor (minutes),
18 realistic features (stage, days after transplanting, recent rain, forecast rain,
ET0, canal schedule, plot, pump, soil percolation…). Model B adds a noisy
farmer-reported water depth (sd 15 mm). True ponding depth is never a feature.

**Prediction metrics (500 held-out test farms):**

| Metric | Model A (no sensor) | Model B (+ reported depth) |
|---|---|---|
| MAE, all days | 12.0 min | 11.0 min |
| MAE, pump days (mean 410 min) | 142 min (~35%) | 131 min |
| Skip accuracy | 98.3% | 98.5% |

MAE by season/scenario (Model A): kharif normal 3.0 min (pump 1% of days),
kharif weak-monsoon 8.7 (3%), rabi normal 15.9 (6%), rabi weak-monsoon 25.1 (9%).

**Closed-loop outcomes (means per season, 120 test farms re-simulated under each policy):**

| Policy | Kharif normal | Kharif weak | Rabi normal | Rabi weak |
|---|---|---|---|---|
| Habit (continuous flooding) pump-hours | 31.4 | 61.6 | 151.0 | 155.7 |
| Smart rule pump-hours | 14.4 | 27.0 | 56.3 | 77.3 |
| AWD + perfect foresight pump-hours | 14.6 | 27.0 | 56.3 | 77.3 |
| ML advice A pump-hours | 12.5 | 16.2 | 39.5 | 49.2 |
| ML advice B pump-hours | 12.6 | 19.2 | 43.2 | 56.6 |
| Stress days: habit / smart / ML-A / ML-B (rabi weak) | — | — | — | 0 / 0.2 / **17.7** / 8.8 |

**Interpretation (honest):**
- The smart rule cuts pump-hours **55% (kharif) / 59% (rabi)** vs habit at ~0 stress
  days. Most of the gain is substituting canal water for pumping (rabi canal use
  88 mm habit → 562 mm smart): habit keeps the field full, so canal water cannot enter.
- Forecast error costs almost nothing (smart ≈ perfect foresight) — thresholds forgive.
- **ML advice over-saves:** 68%/72% fewer pump-hours than habit, but by under-pumping —
  8.6 mean stress days in rabi (17.7 in weak-monsoon) vs 0.2 for the rule. False skips
  and regression-to-the-mean compound in closed loop. Model B (farmer depth report)
  roughly halves the stress, showing the report's value, but does not eliminate it.
- Conclusion: ship the rule (or ML wrapped in rule-based safety constraints:
  never skip at flowering when depth is low/unknown, asymmetric loss penalising
  false skips, conservative minutes bias). Raw ML minutes are not farmer-safe yet.

**Kharif vs rabi:** kharif is rain/canal dominated — advice is mostly "skip", errors
are cheap, flood/drainage matters. Rabi is pump-dependent — advice quality and
stress risk concentrate there, especially in weak-monsoon years.

## 7. Test harness

**22 tests, 22 passed, 0 failed** (`pytest tests/ -q`, ~25 s; counts in
`test_results.json`, regenerated by `run_all.py`).

Coverage: water-balance mass conservation + bounds (bund cap, 600 min/day cap);
ET0 plausibility/monotonicity; decision rule (skip on sufficient ponding/rain/canal,
pump when low, flowering never defers when critical, maturity never pumps);
pump-minutes unit conversion; ML policy wrapper sanity (skip logic, non-negative,
capped, maturity); data schema + split disjointness; EN/Telugu message content.

**Extreme scenarios** (`tests/test_extreme_scenarios.py`, outcomes also in audit report):
- **Flood/cyclone** (450 mm in 3 days): 0 pump minutes on flood days, runoff over
  bund, ponding capped at 150 mm, advice = skip + drainage warning (EN/Telugu). ✅
- **Severe drought** (rabi, zero rain, canal never delivers): survival pumping within
  the 600 min/day cap; sensitive-stage stress days ≤5 (a few remain because the rule
  defers on *scheduled* canal water that never arrives — a real canal-failure risk,
  kept visible rather than tuned away); drought alert + message fire. ✅
- **Power outage** (15 days across panicle/flowering, pump-only supply): actual
  pumping forced to 0 while advice is still computed and logged
  (`advised_minutes` vs `pump_minutes`), stress accumulates vs no-outage baseline,
  recovery-day advice refills with stage-priority messaging; outage at season start
  handled without crash. ✅

## 8. Observability

`audit.serve_prediction()` is the single serving path; every request appends a JSON
line to `logs/audit_log.jsonl` (UTC timestamp, inputs, model version/seed, output
incl. EN/Telugu message, latency ms). Demo serves 60 stratified held-out requests so
the log is populated in-repo. `reports/audit_report.html` is a self-contained report
(double-click, no server): requests over time, irrigate/skip breakdown, pump-minutes
distribution, model metrics, data summary, test results, extreme-scenario outcomes;
`reports/audit_summary.md` is its markdown twin. Production extension (centralised
logging, drift monitoring, alerting) is documented in the docs file §5.

## 9. Known limitations and risks

1. **Sim-to-real gap is the whole ballgame.** Labels inherit simulator assumptions:
   percolation rates, Kc values, canal rotation/reliability, forecast skill, pump
   derating. Within-simulation accuracy (98.3%) says nothing about field accuracy.
2. **ML closed-loop under-pumping** (§6) — deploying raw ML advice would stress crops
   in exactly the weak-monsoon rabi conditions the product exists for.
3. **Canal schedule adherence unvalidated.** The rule defers pumping on scheduled
   canal water; if real rotations slip more than modelled, stress days rise
   (visible in the drought test).
4. **Weather grounding limits:** ERA5 grid ≠ Bantumilli microclimate; diurnal range
   widened by assumption; forecast-error model is stylised, not IMD-verified.
5. **No yield model.** "Stress days" is a proxy; production/price impact unquantified.
6. **Farmer behaviour untested:** trust in "skip" advice, reported-depth accuracy
   (Model B assumes sd 15 mm), power availability patterns, shared borewells.
7. **Coastal salinity, drainage congestion, and submergence tolerance** not modelled.
8. **Economics not modelled:** free/subsidised farm power in AP/Telangana changes who
   benefits from pump-hour savings (state/discom vs farmer) — payer analysis is in the
   companion concept sketch, not this prototype.

## 10. Future enhancements roadmap

1. **Safety-wrapped ML:** rule constraints around ML (flowering floor, false-skip
   penalty, conservative bias); re-run closed loop until stress ≈ rule at lower
   pump-hours. *(Highest priority — §6 finding.)*
2. **Pilot calibration:** measure percolation, canal adherence, pump discharge vs
   water table, reported-depth accuracy in Bantumilli fields; refit parameters.
3. **Real weather:** IMD/Open-Meteo live forecast ingestion at the documented
   swap-in point; verify forecast-error model against IMD district forecasts.
4. **Canal reliability learning** per outlet; stop deferring when reliability is low.
5. **Extreme-scenario depth:** submergence-duration tracking, pre-emptive pumping
   ahead of known outages, multi-plot recovery scheduling, diesel/solar fallback.
6. **Delivery:** WhatsApp/IVR Telugu voice advisory; AWD-tube depth reporting (Model B).
7. **Platform layer:** aggregate daily advisory data toward district production
   forecasting (area × yield) to inform price/supply expectations — separate
   prototype, needs seasons of real data and consent design.
8. **Production observability:** centralised logging, drift monitoring, alerting (§8).
