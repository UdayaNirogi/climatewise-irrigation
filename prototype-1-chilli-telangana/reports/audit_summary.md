# Audit summary

- Requests logged: 75
- Served by model: {'A': 35, 'B': 20, 'A_fallback_no_report': 20}
- Farmer reports: {'none': 55, 'wet': 11, 'moist': 9}
- Actions: {'skip': 51, 'skip_rain': 7, 'irrigate': 3, 'flood_skip': 1, 'drought_survival': 1, 'power_outage': 12}
- Pump-minutes: mean 20, max 590
- Latency ms: mean 22.7, max 161.3
- Data files: model.pkl: 2.05 MB; model_A.pkl: 2.05 MB; model_B.pkl: 2.19 MB; sample_1000_rows.csv: 0.28 MB; test.csv.gz: 4.98 MB; train.csv.gz: 19.91 MB

## Model metrics & rollout
# Results (actual run, seed-fixed)

Dataset: 2,000 synthetic farm-seasons x 140 days
(half normal monsoon, half weak-monsoon). Test split by farm (400 farms).

## Model A vs Model B vs physics-oracle labels (held-out farms)
Model A = product-realistic features only, no farmer input.
Model B = Model A + farmer feel-test report (dry/moist/wet category,
simulated from hidden depletion with per-farmer bias + daily noise;
see `farmer_report.py`). Low/high = sensitivity to report quality.

| Model | MAE min/day | MAE on irrigate-days (min) | Skip/irrigate accuracy |
|---|---|---|---|
| A (no farmer input) | 21.3 | 137.2 | 94.6% |
| B (main report noise) | 21.2 | 132.8 | 94.6% |
| B (low report noise) | 20.5 | 119.5 | 94.9% |
| B (high report noise) | 21.2 | 134.9 | 94.7% |

Oracle irrigates on 10.5% of days.

## Closed-loop rollout, per farm-season (300 fresh farms each, same farms for all policies)
| Scenario | Policy | Water applied (mm) | Pump hours | Stress days | Irrigation events | Deep percolation (mm) |
|---|---|---|---|---|---|---|
| normal | habit | 600 | 113.9 | 18.8 | 20 | 216 |
| normal | oracle | 439 | 86.0 | 15.9 | 14 | 24 |
| normal | ml_A | 423 | 82.7 | 40.6 | 14 | 23 |
| normal | ml_B | 429 | 83.8 | 35.9 | 14 | 24 |
| normal | ml_B_low_noise | 436 | 85.4 | 25.8 | 14 | 25 |
| normal | ml_B_high_noise | 425 | 83.0 | 39.6 | 14 | 24 |
| weak_monsoon | habit | 600 | 125.2 | 19.6 | 20 | 192 |
| weak_monsoon | oracle | 449 | 98.5 | 16.8 | 15 | 10 |
| weak_monsoon | ml_A | 433 | 94.6 | 45.4 | 15 | 10 |
| weak_monsoon | ml_B | 439 | 96.1 | 38.4 | 15 | 10 |
| weak_monsoon | ml_B_low_noise | 446 | 97.7 | 28.4 | 15 | 11 |
| weak_monsoon | ml_B_high_noise | 435 | 95.4 | 42.6 | 15 | 10 |

Habit baseline = fixed 30 mm every 7 days regardless of rain.
Oracle = physics policy with perfect soil-moisture knowledge (upper bound).
ML A = model policy, no soil sensor, no farmer input.
ML B = model policy + daily farmer feel-test report (simulated noise).

## Sample farmer messages (Model A policy, one weak-monsoon farm)
- Day 0: No irrigation needed today. Check again tomorrow.
  - ఈరోజు నీరు అవసరం లేదు. రేపు మళ్లీ చూడండి.
- Day 14: No irrigation needed today. Check again tomorrow.
  - ఈరోజు నీరు అవసరం లేదు. రేపు మళ్లీ చూడండి.
- Day 28: No irrigation needed today. Check again tomorrow.
  - ఈరోజు నీరు అవసరం లేదు. రేపు మళ్లీ చూడండి.
- Day 42: Skip irrigation today — rain expected (~14 mm in 2 days). Soil has enough moisture for now.
  - ఈరోజు నీరు పెట్టవద్దు — వర్షం వచ్చే అవకాశం ఉంది. నేలలో తేమ సరిపోతుంది.
- Day 56: Run the pump 401 minutes this morning. Crop is thirsty, no good rain expected.
  - ఈరోజు ఉదయం పంపు 401 నిమిషాలు నడపండి. పంటకు నీరు అవసరం, వర్షం లేదు.
- Day 70: No irrigation needed today. Check again tomorrow.
  - ఈరోజు నీరు అవసరం లేదు. రేపు మళ్లీ చూడండి.
- Day 75: Run the pump 497 minutes this morning. Crop is thirsty, no good rain expected.
  - ఈరోజు ఉదయం పంపు 497 నిమిషాలు నడపండి. పంటకు నీరు అవసరం, వర్షం లేదు.
- Day 84: Run the pump 515 minutes this morning. Crop is thirsty, no good rain expected.
  - ఈరోజు ఉదయం పంపు 515 నిమిషాలు నడపండి. పంటకు నీరు అవసరం, వర్షం లేదు.
- Day 98: No irrigation needed today. Check again tomorrow.
  - ఈరోజు నీరు అవసరం లేదు. రేపు మళ్లీ చూడండి.
- Day 112: No irrigation needed today. Check again tomorrow.
  - ఈరోజు నీరు అవసరం లేదు. రేపు మళ్లీ చూడండి.


## Test harness
```
.......................                                                  [100%]
23 passed in 5.29s

```
