# Prototype 2 — Paddy Pump-Minutes Advisor, Bantumilli (Krishna District)

**Question this prototype answers:** Can synthetic data train a model that predicts
how long a paddy farmer's pump should run today — "run 50 minutes" or "skip today" —
for flooded rice at Bantumilli, Krishna district, Andhra Pradesh (coastal Krishna delta)?

**Short answer:** Yes, with a physics-first design. The core is not ML; it is a daily
field water balance for flooded rice (standing-water depth), driven by FAO-56 crop
water use. Synthetic farm-seasons generated from that physics train an ML model that
predicts the recommendation from information a real product could actually know
(no sensor in the field). Closed-loop simulation then measures water/pump-hours saved
versus the continuous-flooding habit. See `README.md` for results and honest limits.

Prototype 1 is the dryland counterpart (chilli, Telangana, soil-moisture based).
This prototype differs in the state variable: **ponding depth** (standing water,
can be negative = water table below surface, AWD practice) instead of soil moisture,
plus **canal water on a release schedule** as a second supply source.

---

## 1. System / data-flow flowchart

```mermaid
flowchart TD
    A[Open-Meteo ERA5 archive<br/>16.06N 81.39E, 2019-2024<br/>data/openmeteo_bantumilli_2019_2024.json] --> B[Monthly weather statistics<br/>rain occurrence/amounts, radiation,<br/>humidity, wind, temperature]
    B --> C[Stochastic weather generator<br/>Markov rain chain + gamma amounts<br/>+ cyclone events + forecast errors]
    C --> D[Daily weather series<br/>rain, Tmax/Tmin, RH, wind, radiation<br/>+ 24h/48h rain forecasts with error]
    D --> E[FAO-56 Penman-Monteith ET0]
    F[Farm parameters<br/>soil/percolation, acres, pump L/s,<br/>canal rotation + reliability, variety duration] --> G
    E --> G[Ponding water balance<br/>storage += rain + canal + pumped<br/>- ETc - percolation - runoff]
    G --> H{Decision rule<br/>storage below stage trigger?}
    H -->|no| I[Skip pumping today]
    H -->|yes| J{Rain forecast or canal<br/>release covers deficit<br/>and stage not critical?}
    J -->|yes| I
    J -->|no| K[Pump minutes = deficit mm<br/>converted via acres + pump discharge]
    I --> L[Labelled synthetic dataset<br/>one row per farm-day]
    K --> L
    L --> M[Feature engineering<br/>realistic features only<br/>NO true ponding depth]
    M --> N[ML models<br/>classifier: pump or skip<br/>regressor: pump minutes]
    N --> O[Daily prediction]
    O --> P[Farmer message<br/>English + Telugu<br/>'Run pump 50 min' / 'Skip today']
    N --> Q[Closed-loop evaluation<br/>ML advice drives the simulator<br/>vs habit / smart rule / perfect foresight]
    Q --> R[Outcomes: pump hours, water mm,<br/>stress days, by season x scenario]
```

## 2. Technical flow diagram (components)

```mermaid
flowchart LR
    subgraph simulate.py
        W1[MONTHLY stats table] --> W2[generate_weather]
        W2 --> W3[et0_fao56]
        W4[make_farm] --> W5[run_season]
        W3 --> W5
        W2 --> W5
        W6[smart_policy<br/>AWD-aware rule] --> W5
        W7[habit_policy<br/>continuous flooding] --> W5
        W5 --> W8[(Daily records<br/>state, decision, label)]
    end
    subgraph train_model.py
        T1[generate: 2000 farm-seasons] --> T2[add_features<br/>rain3/7/14, month,<br/>noisy reported depth]
        T2 --> T3[train_eval<br/>HistGradientBoosting<br/>split by farm-season]
        T3 --> T4[Model A: no depth report]
        T3 --> T5[Model B: + farmer-reported depth]
        T4 --> T6[ml_policy_factory<br/>closed-loop advice]
        T5 --> T6
        T6 --> T7[outcomes vs baselines<br/>habit / smart / AWD-perfect]
        T7 --> T8[results.json + tables]
    end
    W8 --> T1
```

### Component notes

| Component | Where | What it does |
|---|---|---|
| Weather grounding | `data/openmeteo_bantumilli_2019_2024.json` | Real ERA5 daily weather 2019–2024 at 16.06°N, 81.39°E, fetched from Open-Meteo archive API (no key). Monthly statistics from this file parameterize the generator. |
| Weather generator | `simulate.generate_weather` | Markov-chain rain occurrence matched to monthly wet-day probability with persistence (observed P(wet\|wet)=0.74); gamma rain amounts; Oct–Nov cyclone-like heavy days; weak-monsoon (El Niño) scenario scales Jun–Sep rain down; generates 24h/48h forecasts with multiplicative error, false alarms, missed heavy rain. |
| ET0 | `simulate.et0_fao56` | FAO-56 Penman-Monteith daily reference evapotranspiration. Approximations: actual vapour pressure from mean RH; net longwave from Rs/Rso ratio. |
| Crop stages | `simulate.STAGES`, `stage_of` | Puddling → establishment → tillering → panicle initiation → flowering → grain filling → maturity/drainage. Each stage has Kc, target ponding depth, pump trigger, stress threshold. |
| Water balance | `simulate.run_season` | State `storage` in mm water-equivalent: >0 = ponding depth; <0 = deficit (water table ≈ \|storage\|/0.45 mm below surface). Daily: +rain +canal +pumped −ETc −percolation (only while ponded) −runoff above 150 mm bund. ET falls as soil dries. |
| Canal supply | `simulate.canal_expected`, farm params | Rotation of on/off day blocks; farmer knows the *schedule*, actual delivery succeeds with farm-specific reliability. Canal inflow up to 20–40 mm/day when open and field below target. Rabi and weak-monsoon scenarios get scarcer canal. |
| Decision rule (labels) | `simulate.smart_policy` | Pump when storage < stage trigger; refill to target; defer if forecast rain covers ≥80% of deficit or canal expected today/tomorrow — unless panicle initiation/flowering with storage <5 mm (critical, never defer). Daily pumping capped at 600 min. |
| Habit baseline | `simulate.habit_policy` | Continuous flooding: pump whenever ponding <40 mm, refill to 60 mm, ignore forecast/canal. |
| ML models | `train_model.train_eval` | `HistGradientBoostingClassifier` (pump vs skip) + `HistGradientBoostingRegressor` (minutes). Train/test split **by farm-season**, never by row. Model A uses realistic features only; Model B adds a noisy farmer-reported water depth (sd 15 mm, rounded to 10 mm). |
| Closed-loop eval | `train_model.outcomes`, `ml_policy_factory` | ML advice actually drives the simulator day by day on 500 held-out farm-seasons, compared against habit, the smart rule, and AWD with perfect rain foresight (upper bound). |

## 3. Tech stack

| Item | Detail |
|---|---|
| Language | Python 3.12.3 |
| Libraries | numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0 (in project `.venv`) |
| Data source | Open-Meteo archive API (ERA5 reanalysis), no API key; raw JSON committed under `data/` |
| ML | scikit-learn `HistGradientBoostingClassifier/Regressor` |
| Outputs | `results.json`, `dataset_sample.csv`, console tables |
| Runtime | ~4 s for 200 seasons simulation-only; full `train_model.py` (2,000 seasons + training + 5-policy closed-loop on 500 farms) takes several minutes, mostly single-row ML prediction in the closed loop |

Setup and run:

```bash
cd climatewise-paddy-bantumilli-prototype
python3 -m venv .venv
.venv/bin/pip install numpy pandas scikit-learn
.venv/bin/python simulate.py       # quick smoke test, 200 seasons
.venv/bin/python train_model.py    # full run: dataset, models, closed-loop outcomes
```

## 4. How to change things in future

### Where the key parameters live (all in `simulate.py` unless noted)

| Parameter | Location | Notes |
|---|---|---|
| Rice Kc by stage, target ponding, pump trigger, stress threshold | `STAGES` dict | FAO-56 rice Kc: ini 1.05, mid 1.20, end 0.90. AWD triggers: tillering −45 mm storage (≈10 cm below surface), grain filling −30 mm; panicle initiation/flowering trigger +20 mm (keep flooded). |
| Stage boundaries | `stage_of(dat, duration)` | Fractions of variety duration; maturity = last 10 days (drainage, no pumping). |
| Percolation by soil | `SOILS` dict | clay 1.5, clay loam 2.5, sandy loam 4.0 mm/day while ponded; per-farm jitter ±20–25% in `make_farm`. |
| Bund height / runoff | `BUND_MM = 150` | Ponding above this is lost as runoff. |
| Porosity (storage ↔ water-table depth) | `POROSITY = 0.45` | Converts negative storage to cm below surface for AWD interpretation. |
| Plot size, pump discharge | `make_farm` | 0.5–3 acres; pump 8–20 L/s; discharge derates up to −25% late-season in rabi/weak-monsoon (falling water table). |
| Canal rotation + reliability | `make_farm`, `canal_expected` | On/off block lengths differ kharif vs rabi; weak monsoon lengthens off-blocks and cuts reliability. Canal flow cap 20–40 mm/day. |
| Weather statistics | `MONTHLY` dict | Monthly tmean, diurnal range, wet-day probability, wet-day mean rain, radiation, RH, wind — from the Open-Meteo file. Rain persistence: `PERSIST`. Cyclone probability: inside `generate_weather`. |
| Forecast error model | end of `generate_weather` | Lognormal multiplicative error (σ=0.55), 18% false-alarm drizzle, 15% missed heavy rain. Tune these to match IMD district forecast skill if you get verification data. |
| Weak-monsoon (El Niño) scenario | `generate_weather`, `make_farm` | Jun–Sep wet-day probability ×0.72, amounts ×0.80; canal scarcer. |
| Daily pumping cap | `run_season` (`min(..., 600)`) | 10 h/day practical/power limit. |
| ML features | `train_model.FEATURES`, `featurize_row` | Add/remove features here; keep `ml_policy_factory` in sync (it builds the same row from simulator context). |
| Model hyperparameters | `train_model.train_eval` | HistGradientBoosting iterations/learning rate. |
| Dataset size / split | `train_model.main` | 2,000 seasons, 500 held-out farms. |

### Add a new crop

1. Add a stage table like `STAGES` with that crop's Kc curve, target/trigger/stress
   thresholds (for dryland crops the state variable becomes soil moisture — see
   Prototype 1; for another flooded crop, reuse ponding storage as-is).
2. Write a `stage_of`-equivalent using that crop's phenology (days after sowing/transplant).
3. Adjust `make_farm` (plot, pump, percolation/soil, season calendar) and the
   transplant/sowing date logic in `train_model.generate`.
4. Retrain (below). The ML layer is crop-agnostic once labels exist.

### Add a new location

1. Fetch historical weather for the coordinates:
   `https://archive-api.open-meteo.com/v1/archive?latitude=..&longitude=..&start_date=2019-01-01&end_date=2024-12-31&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,shortwave_radiation_sum,wind_speed_10m_max,relative_humidity_2m_mean&timezone=Asia%2FKolkata`
2. Compute monthly statistics (wet-day probability, wet-day mean, radiation, RH, wind,
   tmean) and replace the `MONTHLY` dict. Check diurnal range sanity — ERA5 coastal
   cells damp it; widen if needed and document.
3. Update `LAT`/`ELEV_M`, soil mix and percolation in `SOILS`/`make_farm`, canal
   parameters for the local irrigation system, and season calendar dates.

### Swap synthetic weather for real IMD / Open-Meteo data

`run_season` only needs a DataFrame with columns
`date, rain, tmax, tmin, tmean, rh, u2, rad, et0, fc24, fc48`.
To use real data: build that frame from IMD gridded/station data or Open-Meteo
(archive for history, forecast API for `fc24/fc48` — use *archived forecasts*, not
actuals, or you leak future information), compute `et0` with `et0_fao56`, and pass it
to `run_season` in place of `generate_weather(...)`. Everything downstream
(labels, features, training, closed-loop) is unchanged. For a live product, the same
frame is built each morning from yesterday's observed rain + today's forecast.

### Retrain

```bash
.venv/bin/python train_model.py
```

This regenerates the synthetic dataset (seed fixed at 42 in `generate`), retrains
Models A and B, reruns closed-loop evaluation, and rewrites `results.json`.
Change the seed or `n_seasons` in `main()` for a fresh draw. There is no saved
model file — training is fast enough to redo; if you need persistence, add
`joblib.dump(reg, "model.pkl")` in `train_eval`.

### Calibration checklist for a real pilot (what synthetic data cannot tell you)

- Actual percolation and bund leakage in Bantumilli fields (measure ponding decline
  on no-rain, no-irrigation days).
- Real canal release schedule adherence vs the published rotation (reliability parameter).
- Pump discharge vs water-table depth across the rabi season (flow-meter a sample).
- Farmer-reported water depth accuracy (validates Model B's noise assumption) —
  an AWD tube makes this a cm reading.
- Yield/stress response at flowering to short dry-downs (validates stress thresholds).
- Whether farmers follow "skip today" advice when canal water is uncertain — trust
  and behaviour, not model accuracy, is usually the binding constraint.

## 5. Observability

- **Audit log:** `audit.serve_prediction()` is the single serving path. Every request
  appends one JSON line to `logs/audit_log.jsonl`: UTC timestamp, full request inputs
  (stage, ponding if known, weather/forecast, canal status, plot, pump), model
  version + data seed, output (irrigate/skip, pump minutes, EN/Telugu message), and
  latency in ms. `python audit.py` runs a demo that serves 60 stratified requests
  from the held-out test set so the log is populated in the repo.
- **Audit report:** `reports/generate_report.py` builds `reports/audit_report.html`
  (self-contained: inline CSS + inline SVG charts, opens by double-click, no server)
  and `reports/audit_summary.md`, covering requests over time, irrigate-vs-skip
  breakdown, pump-minutes distribution, model metrics, data summary, test-harness
  results, and extreme-scenario outcomes. Regenerated by `run_all.py`.
- **In production this extends to:** centralised log shipping (e.g. structured JSON
  to a log platform), per-request tracing IDs, input-distribution drift monitoring
  (forecast rain, stage mix, canal availability vs training distribution),
  outcome tracking (did the farmer pump? reported depth next day vs predicted need),
  alerting on latency/error spikes and on advice anomalies (e.g. irrigate advice
  during flood warnings), and periodic retraining with drift-triggered review.
  An optional Streamlit dashboard could sit on the same JSONL, but the static HTML
  report is the dependency-free default.

## 6. Future enhancements

Extreme scenarios already implemented as tests (`tests/test_extreme_scenarios.py`)
and hooks in the advisory layer (`simulate.advisory_flags`, `farmer_message`,
`run_season(..., outage_days=...)`):

1. **Flood / cyclone** — implemented: advice is skip + drainage warning when ponding
   >100 mm or forecast rain >60 mm; runoff capped at bund height. Future: submergence
   duration tracking by stage (tolerance varies, e.g. submergence-tolerant varieties),
   post-flood nutrient/disease advisory, drainage-channel capacity constraints.
2. **Severe drought / canal failure** — implemented: survival irrigation within the
   600 min/day pump cap, drought alert when storage is far below trigger with no
   relief expected; test shows a few sensitive-stage stress days remain because the
   rule defers on *scheduled* canal water that never arrives. Future: learn canal
   reliability per outlet and stop deferring when reliability is low; borewell
   water-table feedback (discharge derating is currently a fixed seasonal curve);
   deficit-irrigation prioritisation across plots.
3. **Power outage (10–15 days)** — implemented: `outage_days` forces actual pumping
   to zero while advice is still computed and logged (`advised_minutes` vs
   `pump_minutes`), stress accumulates, first recovery day advises refill with
   stage-priority messaging. Future: pre-emptive pumping when outage risk is known
   (grid alerts), diesel/solar pump fallback advice, multi-plot recovery scheduling
   under limited power hours.

Other roadmap items: real IMD forecast ingestion; farmer-reported depth via AWD tube
(Model B path) with report-quality checks; yield/stress-response model to convert
stress days into production impact; per-outlet canal reliability learning;
WhatsApp/IVR delivery in Telugu; pilot calibration (percolation, discharge,
canal adherence) before any accuracy claim is made to farmers.
