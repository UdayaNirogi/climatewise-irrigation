# Prototype 1 — Chilli Pump-Minutes Advisory (Telangana)

*Built 2026-12-12. Purpose: test whether synthetic data can train a model
that tells a smallholder farmer each morning "run the pump X minutes" or
"skip today, rain coming" — without a soil sensor on every farm. This
document explains exactly how it was developed so it can be modified
months later without reverse-engineering the code.*

## 1. System / data-flow flowchart

```mermaid
flowchart TD
    A[Real climate data<br/>Open-Meteo archive, Warangal 2023-2025] -->|fit monthly means| B[Stochastic weather generator<br/>Markov rain + gamma amounts]
    B --> C[Synthetic farm-seasons<br/>2,000 farms x 140 days<br/>half normal / half weak-monsoon]
    D[FAO-56 agronomy<br/>Kc curve, soils, root depth] --> E[Soil water balance simulator<br/>hidden depletion state Dr]
    C --> E
    E --> F[Oracle decision rule<br/>irrigate if Dr >= RAW,<br/>defer if rain forecast covers deficit]
    F -->|label: pump minutes| G[Synthetic labelled dataset<br/>280k daily records]
    G -->|split by farm, 1600/400| H[Model A: gradient boosting<br/>product-realistic features only]
    E -.->|hidden Dr + bias/noise| FR[Farmer feel-test report<br/>dry / moist / wet]
    FR --> HB[Model B: Model A features<br/>+ farmer_report]
    H --> I[Daily prediction<br/>pump minutes or skip]
    I --> J[Farmer message<br/>English + Telugu voice/text]
    H --> K[Closed-loop rollout evaluation<br/>A vs B vs habit vs oracle]
    HB --> K
    K --> L[results_summary.md<br/>water, pump hours, stress days]
```

## 2. Technical flow diagram

```mermaid
flowchart LR
    subgraph simulate.py
        W[gen_weather<br/>Tmax/Tmin/RH/wind/radiation/rain] --> ET[et0_fao56<br/>Penman-Monteith ET0]
        ET --> WB[Farm.step<br/>Dr += Kc*ET0 - 0.85*rain - irrigation]
        KC[kc_at<br/>chilli Kc by stage] --> WB
        WB --> OR[Farm.oracle_minutes<br/>threshold + forecast deferral<br/>mm to minutes via area/discharge]
        FC[forecast_rain<br/>imperfect forecast] --> OR
        OR --> DS[(generate_dataset<br/>features + label + hidden Dr)]
    end
    subgraph farmer_report.py
        DS --> FRP[add_report_column<br/>dry/moist/wet from hidden Dr/RAW<br/>per-farmer bias + daily noise]
    end
    subgraph train_model.py
        DS --> TR[Model A: two-stage HistGradientBoosting<br/>classifier + depth regressor, 1,600 farms]
        FRP --> TRB[Model B: same architecture<br/>+ farmer_report feature<br/>low/main/high noise sensitivity]
        TR --> EV[Evaluate on 400 held-out farms<br/>MAE minutes, skip accuracy]
        TRB --> EV
        TR --> RO[rollout<br/>habit vs oracle vs ML A vs ML B<br/>300 fresh farms x 2 scenarios]
        TRB --> RO
        RO --> RS[results_summary.md<br/>+ sample farmer messages]
    end
```

Daily loop inside one farm-season:

```mermaid
flowchart TD
    S[Start of day: hidden depletion Dr] --> F[Build features<br/>DAS, stage, ET0, rain history,<br/>forecast, soil, plot, pump]
    F --> P{Policy decision<br/>oracle / ML / habit}
    P -->|minutes > 0| IR[Apply irrigation mm<br/>= minutes x discharge / area]
    P -->|0| SK[Skip]
    IR --> U[Update water balance<br/>ETc out, rain + irrigation in,<br/>percolation if overfull]
    SK --> U
    U --> ST{Dr > RAW?}
    ST -->|yes| SD[Count stress day]
    ST -->|no| ND[OK]
    SD --> NX[Next day]
    ND --> NX
```

## 3. Tech stack

| Component | Choice | Version used |
|---|---|---|
| Language | Python | 3.12.3 |
| Numerics | NumPy | 2.5.5 |
| Data frames | pandas | 3.1.2 |
| ML | scikit-learn `HistGradientBoostingClassifier` + `HistGradientBoostingRegressor` (Models A and B) | 1.10.0 |
| Climate grounding | Open-Meteo archive API (free, no key) | Warangal 17.97N 79.59E, 2023–2025 daily |
| Agronomy | FAO-56 (Penman-Monteith ET0, Kc tables, water balance) | Allen et al., 1998 |

No database, no web framework, no GPU. Core files: `simulate.py`
(physics + synthetic data), `farmer_report.py` (Model B report
simulation), `train_model.py` (training + evaluation).
Dependencies install into a local `.venv` (see README).

## 4. How it was developed (decisions and why)

1. **Physics first, ML second.** Pump-minutes is mostly settled agronomy
   arithmetic (soil water balance), so the simulator is the product core
   and the label generator. ML only learns to imitate the physics policy
   from features available without sensors. If the physics is wrong for a
   village, no amount of ML fixes it — calibration beats model size.
2. **Weather grounded in real data, then made stochastic.** Monthly means
   (Tmax/Tmin/RH/wind/radiation/rain probability/rain amount) were
   computed from real Open-Meteo daily data for Warangal 2023–2025 and
   hard-coded as tables at the top of `simulate.py`. Seasons are random
   draws around those means (Markov rain occurrence for wet-spell
   clustering, gamma amounts), so 2,000 seasons cover far more weather
   variety than 3 real years.
3. **Weak-monsoon scenario** (El Niño-like): Jun–Oct rain occurrence
   ×0.70, amount ×0.75. Half the farms use it, so the model sees drought
   behaviour in training, not just in evaluation.
4. **Hidden state honesty.** True soil depletion `Dr` drives the oracle
   label but is **not** an ML feature (`dr_hidden` is recorded only for
   analysis). The model must infer soil moisture from rain history,
   irrigation history, ET0 and crop stage — the real product constraint.
5. **Imperfect forecast.** The product sees a noisy rain forecast
   (multiplicative error, 15% missed events, 12% false alarms), because
   skip decisions in reality are made on forecasts, not on actual rain.
6. **Honest evaluation.** Train/test split **by farm-season**, never by
   row (rows from one farm leak). Then closed-loop rollout: each policy
   actually drives the simulator for full seasons, so compounding errors
   (e.g. chronic under-watering) show up as stress days. Baselines:
   farmer habit (fixed 25 mm every 3 days) and oracle (perfect soil
   knowledge = upper bound).
7. **Product rule:** predicted minutes < 15 → message says "skip".
   Avoids silly "run pump 4 minutes" messages.
8. **Model A / Model B split (added 2026-12-13, mirrors Prototype 2).**
   Paddy Model B adds a farmer-reported ponding depth — standing water is
   visible, and it halved ML stress days there. Chilli soil moisture is
   not visible, so Model B here adds a coarse feel-test category
   (dry/moist/wet) simulated in `farmer_report.py`: true category from
   Dr/RAW (<0.5 wet, 0.5–1 moist, ≥1 dry — the dry boundary is the oracle
   trigger), perceived with a persistent per-farmer bias (sd 0.15) plus
   daily noise (sd 0.30, log-ratio units). Report noise uses separate RNG
   streams, so Model A data/split/metrics are unchanged bit-for-bit
   (verified: A reproduces MAE 21.3 / 94.6% / rollout exactly).
   Result: B helps modestly at main noise (stress days 40.6→35.9 normal,
   45.4→38.4 weak monsoon); low-noise B (trained/consistent feel test)
   cuts stress ~36% (25.8 / 28.4); high-noise B barely helps (39.6 /
   42.6). Serving falls back to Model A when no report is supplied, and
   the audit log records which model served each request.

## 5. How to change things in future

### Where the key parameters live (all in `simulate.py`, top of file)

| To change… | Edit… |
|---|---|
| Climate / location means | `TMAX, TMIN, RH, WIND, RAD, PRAIN, RAINAMT` monthly tables; `LAT`, `ELEV` |
| Crop coefficients | `KC_INI, KC_MID, KC_END`, `STAGES` (stage lengths), `ZR_MAX` (root depth), `P_DEPL` |
| Soil types | `SOILS` dict (fc/wp per soil) and choice probabilities in `Farm.__init__` |
| Plot / pump ranges | `Farm.__init__`: `area_acre` uniform range, `pump_lpm0` range, seasonal discharge drop |
| Season timing | `start_doy` range in `Farm.__init__` (288–320 = mid-Oct–mid Nov, rabi) |
| Irrigation threshold / deferral | `Farm.oracle_minutes`: `Dr >= RAW`, forecast-cover fraction 0.7, cap 720 min |
| Effective rainfall | `Farm.step`: `0.85 * rain` |
| Forecast quality | `forecast_rain`: miss/false-alarm rates, lognormal sigma |
| Weak-monsoon severity | `gen_weather`: 0.70 / 0.75 multipliers |
| Habit baseline | `habit()` in `train_model.py` (30 mm / 7 days) |
| Skip threshold | `< 15` minutes in `train_model.py` |
| Farmer report categories / noise | `farmer_report.py`: `WET_MAX`, `MOIST_MAX`, `NOISE_LEVELS` (low/main/high daily+bias sd) |
| Model A/B feature sets | `FEATURES_A` / `FEATURES_B` in `train_model.py` |

### Add a new crop
1. Look up FAO-56 Table 12 values (Kc ini/mid/end, stage lengths, root
   depth, p) for the crop.
2. Replace the `KC_* / STAGES / ZR_MAX / P_DEPL` constants (or refactor
   them into a `CROPS` dict keyed by name and pass crop into `Farm`).
3. Adjust `start_doy` to the crop's sowing/transplant window.
4. Retrain (below). Note: paddy/rice needs a different water model
   (ponded water, percolation) — do not just swap Kc values.

### Add a new location
1. Fetch monthly means from Open-Meteo archive for the new lat/lon:
   `https://archive-api.open-meteo.com/v1/archive?latitude=..&longitude=..&start_date=2023-01-01&end_date=2025-12-31&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,relative_humidity_2m_mean,wind_speed_10m_mean,shortwave_radiation_sum`
2. Replace the monthly tables and `LAT`/`ELEV`.
3. Update soil mix probabilities to local soils.

### Swap synthetic weather for real IMD / Open-Meteo data
- Replace `gen_weather()` with a loader returning the same dict of numpy
  arrays (`doy, month, tmax, tmin, rh, wind, rad, rain, et0`), computing
  `et0` via the existing `et0_fao56()`. Everything downstream is
  unchanged.
- For a live product: daily forecast (IMD / Open-Meteo forecast API)
  replaces `forecast_rain()`; observed rain replaces generator rain;
  the water balance runs per registered farm with state persisted
  between days. The oracle rule then becomes the product policy, and
  the ML model is only needed if you want to correct physics with
  learned residuals from pilot data.

### Retrain / rerun
```bash
.venv/bin/python train_model.py   # regenerates data (seed-fixed), retrains, rewrites results_summary.md
```
- More data: `generate_dataset(2000)` → larger N in `train_model.py`
  (runtime scales linearly; ~200 farms ≈ 30 s generation).
- Different model: swap the two-stage HistGradientBoosting pair in
  `train_model.py` (`train_two_stage`); keep the farm-level split and
  rollout evaluation. Models save to `data/model_A.pkl` /
  `data/model_B.pkl`; `data/model.pkl` is kept as an alias of Model A
  for backwards compatibility.
- Seeds: `RNG_SEED` in `simulate.py`, split seed and rollout seed in
  `train_model.py` — change them to check result stability.

### From prototype to pilot (calibration checklist)
1. Measure pump discharge per farm (bucket + stopwatch) at onboarding;
   re-measure mid-season.
2. Soil FC/WP per cluster via a few shared sensors; compare simulated
   Dr against sensor moisture and correct the balance.
3. Validate Kc and stage lengths for the local chilli variety.
4. Score forecast skill for the specific mandal; tune deferral rule.
5. Track farmer compliance (did they run the pump?) — advice followed
   is the real label for v2 training.
6. Measure farmer feel-test reliability against sensor moisture (report
   vs true Dr/RAW, per-farmer bias); retune `NOISE_LEVELS` and decide
   whether Model B earns its extra farmer effort.


## 6. Model design note (v1 lesson, kept deliberately)

The first run trained a single regressor directly on pump **minutes**.
It failed in closed loop (severe under-irrigation): 95% of labels were
zero and minutes conflate depth with plot area / pump discharge, a
division ML should not have to learn. Current design is two-stage:
classifier for irrigate-vs-skip + regressor for irrigation **depth (mm)**
on irrigate-days, converted to minutes deterministically
(`depth × area / discharge`). Season was also moved from kharif
(monsoon, mostly rainfed, advisory rarely matters) to **rabi**
(irrigated dry season, where daily advice has value).

## 7. Data files, one-click regeneration, tests, observability

- **Data:** `data/train.csv.gz` (224,000 rows), `data/test.csv.gz`
  (56,000 held-out rows), both including hidden `dr_hidden` and the
  simulated `farmer_report` column; `data/sample_1000_rows.csv`;
  `data/model_A.pkl`, `data/model_B.pkl`, `data/model.pkl` (alias of A).
- **One click:** `make all` (or `.venv/bin/python run_all.py`)
  regenerates data, both models, results, tests, audit log and report.
- **Tests:** `tests/test_prototype.py` + `tests/test_model_b.py`,
  23 pytest tests, all passing (`reports/test_results.txt`): ET0/Kc,
  water balance, decision rule, flood/drought/power-outage scenarios,
  schema, report simulation, missing-report fallback, audit logging.
- **Observability:** `audit.py` logs every served request to
  `logs/audit_log.jsonl` (timestamp, **model name A/B/fallback**,
  farmer report, inputs, model version, output, latency);
  `demo_audit.py` seeds A, B and fallback traffic incl. extremes;
  `make_report.py` builds self-contained `reports/audit_report.html`
  + `audit_summary.md`. Production: centralised log shipping, drift
  monitoring on inputs/advice rates, latency alerting, outcome joins.

## 8. Future enhancements

- **Extreme-scenario handling (hooks exist in `advisory.py`, tested):**
  flood (skip + drainage warning), severe drought (survival-irrigation
  priority), 10–15 day power outage (stress tracking + split recovery
  irrigation). Future: integrate real flood alerts, borewell-level
  telemetry, and grid-outage feeds instead of caller-supplied flags.
- Real weather/forecast ingestion (IMD / Open-Meteo) replacing the
  synthetic generator; per-farm persistent water-balance state.
- Pilot calibration: cluster soil sensors, measured pump discharge,
  local Kc, forecast-skill scoring, farmer compliance tracking.
- Yield model on top of stress days; drip-irrigation variant
  (frequent small depths); more crops (paddy needs ponded-water model).
- Data flywheel: aggregated sowing/irrigation data → district
  production forecasting (phase-2 B2B/government revenue).
- Optional Streamlit dashboard over the audit log (static HTML report
  remains the zero-dependency default).
