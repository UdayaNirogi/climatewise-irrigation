# ClimateWise Irrigation

Daily irrigation advice for small farmers in South India: exactly how long to
run the pump today — or skip, because rain is coming.

The idea: combine FAO-56 crop water-balance physics with weather forecasts to
give a plot-specific answer in pump minutes, in Telugu, without expensive
hardware. Synthetic farm-seasons generated from the physics train a model that
predicts irrigate/skip and pump minutes from observable inputs.

## Prototypes

- **[Prototype 1 — Chilli, Telangana](prototype-1-chilli-telangana/)**
  Rabi-season chilli. 2,000 synthetic farm-seasons (weather fitted to real
  Open-Meteo Warangal data), two-stage gradient-boosting model.
  Skip/irrigate accuracy 94.6%; closed-loop water use −30% vs fixed-schedule
  habit, with an honest stress-day trade-off documented in the project report.
  See [PROJECT_REPORT.md](prototype-1-chilli-telangana/PROJECT_REPORT.md) and
  the [design doc](prototype-1-chilli-telangana/docs/PROTOTYPE-1-CHILLI-TELANGANA.md).
- **[Prototype 2 — Paddy, Bantumilli (Krishna district, AP)](prototype-2-paddy-bantumilli/)**
  Ponding-depth water balance with canal rotation and AWD. 2,000 synthetic
  farm-seasons grounded in real ERA5 weather. Smart rule cuts pump-hours
  55–59% vs continuous flooding at ~0 stress days; raw ML under-pumps in
  weak-monsoon rabi, so a safety-wrapped design is required — documented in
  the [project report](prototype-2-paddy-bantumilli/PROJECT_REPORT.md).

Combined overview: [PROJECT_REPORT.md](PROJECT_REPORT.md)

## Each prototype includes

- Simulation + training code, one-command regeneration (`make all`)
- Synthetic data (train / test / held-out), test harness (pytest) including
  flood, drought, and multi-day power-outage scenarios
- Observability: audit log of every advice request + HTML audit report
- Design doc with flowcharts, tech stack, and how-to-change guide
- Complete project report with real run numbers

## Status

Research prototypes graded against their own physics simulation. The
sim-to-real gap is unproven: a field pilot must calibrate soil parameters,
measured pump discharge, crop coefficients, and forecast skill before any
field claim is made.
