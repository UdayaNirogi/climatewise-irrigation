# Audit summary — Paddy Bantumilli prototype

- Model: `paddy-bantumilli-v1`, data seed 42, 2000 synthetic farm-seasons
- Model A: MAE 12.0 min (all days), 142.3 min (pump days), skip accuracy 98.3%
- Model B (+ farmer-reported depth): MAE 11.0 min, skip accuracy 98.5%
- Pump-hours saved vs continuous-flooding habit (ML advice): kharif 68%, rabi 72%
- Audit log: 60 requests (27 irrigate / 33 skip), mean latency 5.52 ms — `logs/audit_log.jsonl`
- Data: train 217,573 rows / 1500 farms (19.21 MB gz), test 72,695 rows / 500 farms (6.47 MB gz)
- Tests: 22 passed, 0 failed
- Extreme scenarios: Flood/cyclone (450mm in 3 days): Pump minutes on flood days: 0 (must be 0); runoff 301mm; max ponding 150mm (bund cap 150); advice = skip + drainage warning; Severe drought (rabi, no rain, canal failure): Survival pumping 84 pump-hours/season, max 600 min/day (cap 600); sensitive-stage stress days 3; Power outage (15 days, panicle/flowering): Pumping during outage: 0 min; stress days 13 vs 3 without outage; recovery-day advice 600 min
- Full report: `reports/audit_report.html` (double-click to open, no server needed)
