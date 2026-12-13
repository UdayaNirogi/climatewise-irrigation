# ClimateWise Irrigation — Combined Project Report

**Date:** 12 December 2026 · **Status:** Two research prototypes built, run
end-to-end, tested, and documented. Not field-validated.

## 1. What this is

ClimateWise gives a small farmer one specific answer each morning: **run the
pump for exactly N minutes today — or skip, because rain is coming.** The
advice is plot-specific (crop, growth stage, soil/ponding state, weather
forecast, pump discharge) and delivered in Telugu, with no expensive hardware
required on the farm.

The motivation: South India faces drought risk under a very strong El Niño
into 2027, borewells are falling, and existing precision-irrigation products
are priced for horticulture farms with hardware budgets. A physics-first,
phone-delivered advisory could reach smallholders — if it is calibrated in a
real pilot.

## 2. Scope

**In scope (done):** two crop/region prototypes; FAO-56 water-balance
simulation; synthetic farm-season generation grounded in real weather data;
ML models predicting irrigate/skip and pump minutes; closed-loop evaluation
against farmer habit and a perfect-knowledge oracle; test harnesses including
flood, drought, and multi-day power-outage scenarios; observability (audit
log + HTML report); full documentation.

**Out of scope (not done):** field validation with real farmers; real-time
weather/forecast integration; voice/WhatsApp delivery; production serving;
any claim that synthetic-trained advice is safe on a real farm today.

## 3. The prototypes

### Prototype 1 — Chilli, Telangana (`prototype-1-chilli-telangana/`)

- Rabi-season chilli; soil water balance (FAO-56 Penman-Monteith ET0, chilli
  Kc by stage); stochastic weather fitted to real Open-Meteo Warangal
  2023–2025 data; normal and weak-monsoon scenarios; imperfect forecasts;
  hidden soil-moisture state the model never sees.
- 2,000 synthetic farm-seasons → 224,000 train / 56,000 held-out test rows,
  split by farm. Two-stage gradient-boosting model (irrigate classifier +
  depth regressor → pump minutes).
- **Results:** skip/irrigate accuracy 94.6%; pump-minutes error 21.3 min/day
  overall. Closed loop: 423 mm water vs 600 mm fixed-schedule habit (−30%),
  pump hours 82.7 vs 113.9, near oracle total water — **but 40.6 crop stress
  days vs the oracle's 15.9.** Right total water, timing partly wrong without
  sensors.
- **Model B (farmer-reported soil moisture):** a coarse dry/moist/wet
  feel-test category with realistic reporting noise. At realistic noise it
  helps modestly — stress days 40.6 → 35.9 (normal) and 45.4 → 38.4 (weak
  monsoon) for ~1 extra pump-hour; a well-trained farmer's low-noise report
  cuts stress ~36%. Report quality is the lever, and feel-test reliability
  is assumed, not measured.
- **Tests:** 23/23 passed, including flood (skip + drainage warning), severe
  drought (survival irrigation), 12-day power outage (stress tracked, split
  recovery irrigation), and Model B fallback to Model A when no farmer
  report is supplied.

### Prototype 2 — Paddy, Bantumilli, Krishna district (`prototype-2-paddy-bantumilli/`)

- Ponding-depth water balance (rain + canal + pump − ETc − percolation −
  runoff), 7 crop stages, alternate wetting-and-drying triggers, canal
  rotation with reliability, weak-monsoon scenario. Weather grounded in real
  Open-Meteo ERA5 2019–2024 data for Bantumilli.
- 2,000 synthetic farm-seasons → 217,573 train / 72,695 test rows, split by
  farm-season. Gradient-boosting models; Model B adds noisy farmer-reported
  water depth.
- **Results:** Model A error 12.0 min/day overall, skip accuracy 98.3%.
  A smart rule cuts pump-hours 55% (kharif) / 59% (rabi) vs
  continuous-flooding habit at ~0 stress days, mostly by substituting canal
  water for pumping. **Red flag:** raw ML advice saves even more water but by
  under-pumping — 17.7 stress days in weak-monsoon rabi vs 0.2 for the rule.
  Raw ML is not farmer-safe; the rule, or safety-wrapped ML, is the
  deployable core. Farmer depth reports (Model B) halve ML stress.
- **Tests:** 22/22 passed, including flood/cyclone (no pumping, drainage
  warning in English/Telugu), drought + canal failure (survival pumping
  within cap), 15-day power outage (stress tracked, recovery refill advice).

## 4. Cross-cutting findings

1. **Physics first, ML second.** Both prototypes generate training data from
   FAO-56 water-balance simulation, not from another model. The ML layer
   learns to approximate the physics decision from observable inputs.
2. **Water saving is easy; timing is hard.** In both crops, models hit near-
   oracle total water but accumulate stress days the oracle avoids. Without
   sensors, state estimation is the bottleneck — cheap farmer feedback
   helps, but how much depends on report quality: visible paddy ponding
   depth halves ML stress days, while a coarse chilli soil feel-test gives a
   modest, quality-dependent gain.
3. **Safety wrapper required.** Unconstrained ML under-irrigates precisely in
   the weak-monsoon conditions where farmers can least afford it. A
   rule-based safety layer around any ML advice is a design requirement, not
   an enhancement.
4. **Season matters.** Kharif paddy is rain-dominated (flood/drainage is the
   problem); rabi is pump-dependent (savings and risk both concentrate there).
   Chilli advice matters most in the irrigated rabi season.

## 5. Data

All synthetic data is saved per prototype: train, test, held-out hidden state
(soil moisture / true ponding), and 1,000-row samples. Large compressed data
files (`train.csv.gz`, `test.csv.gz`, model files) are regenerated by
`make all` / `python run_all.py` in each prototype folder. Weather generators
are fitted to real Open-Meteo data, which is included where used.

## 6. Observability

Every advice request is written to a structured audit log (timestamp, inputs,
model version, output, latency), and each prototype generates a
self-contained HTML audit report: requests over time, irrigate vs skip,
pump-minutes distribution, model metrics, test results, extreme-scenario
outcomes. Demo requests populate the logs in-repo.

## 7. Limitations

- **Sim-to-real gap is unproven.** Models are graded against their own
  physics. Simulator assumptions (soil parameters, percolation, canal
  reliability, forecast skill, pump discharge vs water table) are plausible,
  not measured.
- No field pilot, no real farmer feedback loop, no delivery channel yet.
- Free farm electricity in Telangana means farmer savings pitch is borewell
  life, time, and yield — not the power bill. The payer is likely government
  or B2B, not the farmer.

## 8. Roadmap

1. Field pilot calibration: soil parameters, measured pump discharge, crop
   coefficients, forecast skill, farmer depth-report reliability.
2. Safety-wrapped advisory: rule layer + ML, stress-day guardrails.
3. Real weather integration (IMD/Open-Meteo forecasts) and Telugu voice
   delivery.
4. Data flywheel: aggregated sowing/irrigation reports → production
   forecasting for government/insurer/bank buyers.
5. Production observability: centralised logging, drift monitoring, alerting.

Per-prototype detail: [Prototype 1 report](prototype-1-chilli-telangana/PROJECT_REPORT.md) ·
[Prototype 2 report](prototype-2-paddy-bantumilli/PROJECT_REPORT.md)
