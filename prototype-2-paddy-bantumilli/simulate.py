"""
Synthetic paddy farm-season simulator for Bantumilli, Krishna district, AP.

Physics core: daily field water balance for flooded rice.
  storage change = rain + canal inflow + pumped irrigation - ETc - percolation - runoff
State variable S (mm water-equivalent relative to a saturated soil surface):
  S > 0  -> standing water (ponding) depth in mm
  S < 0  -> soil-water deficit below surface (water table ~ |S|/porosity mm below surface)

Weather generator parameters are grounded in Open-Meteo ERA5 archive data for
16.06N, 81.39E (Bantumilli area), 2019-2024, saved in data/. Monthly rainfall
occurrence/amounts, radiation, humidity and wind come from that file's monthly
statistics (see README). ERA5 diurnal temperature range at this coastal grid
cell is unrealistically damped (~1.5 C), so tmax/tmin are widened around the
observed daily mean using typical coastal-AP diurnal ranges; stated in README.
"""
import numpy as np
import pandas as pd

LAT = 16.03          # Bantumilli, Krishna district
ELEV_M = 5.0
POROSITY = 0.45      # soil pore fraction: 100 mm water-table drop ~ 45 mm storage
BUND_MM = 150.0      # bund height; ponding above this runs off
ACRE_M2 = 4046.86

# Monthly stats from Open-Meteo archive 2019-2024 at 16.06N 81.39E (see README).
# tmean: (tmax+tmin)/2 observed; diurnal: widened typical range (assumption);
# p_wet: P(rain>=1mm); wet_mean: mean mm on wet days; rad: MJ/m2/day;
# rh: %; wind10: mean daily max km/h (converted to mean u2 in code).
MONTHLY = {
    #      tmean diurnal p_wet wet_mean  rad    rh   wind10max
    1:  (25.1, 7.0, 0.12,  5.3, 17.9, 77, 23.2),
    2:  (25.8, 7.5, 0.04,  4.0, 20.7, 78, 23.4),
    3:  (27.3, 8.0, 0.05, 16.2, 22.6, 81, 23.9),
    4:  (28.9, 8.0, 0.04,  8.0, 23.7, 83, 26.0),
    5:  (30.0, 7.5, 0.20, 15.2, 21.9, 82, 29.2),
    6:  (29.9, 6.0, 0.46,  8.0, 19.5, 80, 31.4),
    7:  (28.5, 5.0, 0.71, 11.8, 17.0, 82, 33.1),
    8:  (28.6, 5.0, 0.60,  9.6, 18.8, 82, 30.5),
    9:  (28.4, 5.0, 0.71, 11.5, 18.2, 82, 27.9),
    10: (28.3, 5.5, 0.59, 12.7, 18.2, 79, 22.5),
    11: (27.1, 6.0, 0.43, 14.6, 16.3, 78, 27.7),
    12: (25.7, 7.0, 0.20, 10.9, 15.9, 78, 27.6),
}
# Rain persistence from data: P(wet|wet)=0.74, P(wet|dry)=0.14 overall.
# We use a Markov chain scaled to match monthly p_wet with persistence ratio.
PERSIST = 0.55  # fraction of the way from independence to yesterday's state

# Rice crop coefficients (FAO-56: Kc ini 1.05, mid 1.20, end 0.90) by stage.
# stage: (kc, target ponding mm, smart-trigger storage mm, stress storage mm)
STAGES = {
    "puddling":        dict(kc=1.05, target=50, trigger=10,  stress=-999),
    "establishment":   dict(kc=1.05, target=30, trigger=10,  stress=-20),
    "tillering":       dict(kc=1.10, target=30, trigger=-45, stress=-70),   # AWD allowed
    "panicle_init":    dict(kc=1.20, target=50, trigger=20,  stress=0),
    "flowering":       dict(kc=1.20, target=50, trigger=20,  stress=0),     # most sensitive
    "grain_filling":   dict(kc=1.10, target=30, trigger=-30, stress=-60),   # mild AWD
    "maturity":        dict(kc=0.90, target=0,  trigger=-999, stress=-999),  # drain, no pumping
}
SOILS = {  # percolation mm/day while ponded (delta alluvial clay is slow)
    "clay": 1.5,
    "clay_loam": 2.5,
    "sandy_loam": 4.0,
}


def stage_of(dat, duration):
    """dat = days after transplanting (negative = land preparation)."""
    if dat < 0:
        return "puddling"
    if dat <= 7:
        return "establishment"
    if dat <= 0.40 * duration:
        return "tillering"
    if dat <= 0.60 * duration:
        return "panicle_init"
    if dat <= 0.75 * duration:
        return "flowering"
    if dat <= duration - 10:
        return "grain_filling"
    return "maturity"


def et0_fao56(tmax, tmin, rh_mean, u2, rs, doy):
    """FAO-56 Penman-Monteith daily ET0 (mm/day). Approximations documented in README:
    ea from RHmean and saturation vapour pressure at Tmean; Rnl from Rs/Rso clear-sky ratio."""
    tmean = (tmax + tmin) / 2.0
    def esat(t):
        return 0.6108 * np.exp(17.27 * t / (t + 237.3))
    es = (esat(tmax) + esat(tmin)) / 2.0
    ea = esat(tmean) * rh_mean / 100.0
    delta = 4098 * esat(tmean) / (tmean + 237.3) ** 2
    gamma = 0.000665 * 101.3 * ((293 - 0.0065 * ELEV_M) / 293) ** 5.26
    # extraterrestrial radiation
    lat = np.radians(LAT)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    decl = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(lat) * np.tan(decl), -1, 1))
    ra = (24 * 60 / np.pi) * 0.0820 * dr * (
        ws * np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.sin(ws))
    rso = (0.75 + 2e-5 * ELEV_M) * ra
    rns = 0.77 * rs
    sigma = 4.903e-9
    rnl = sigma * ((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2 * \
        (0.34 - 0.14 * np.sqrt(max(ea, 0))) * (1.35 * min(rs / max(rso, 0.1), 1.0) - 0.35)
    rn = rns - max(rnl, 0.0)
    et0 = (0.408 * delta * rn + gamma * 900 / (tmean + 273) * u2 * max(es - ea, 0)) / \
          (delta + gamma * (1 + 0.34 * u2))
    return max(et0, 0.5)


def generate_weather(rng, start_date, n_days, scenario="normal"):
    """Stochastic daily weather. scenario: 'normal' or 'weak_monsoon' (El Nino-like)."""
    dates = pd.date_range(start_date, periods=n_days, freq="D")
    rain = np.zeros(n_days); tmax = np.zeros(n_days); tmin = np.zeros(n_days)
    rh = np.zeros(n_days); u2 = np.zeros(n_days); rad = np.zeros(n_days)
    wet_yesterday = False
    temp_anom = 0.0
    for i, d in enumerate(dates):
        tmean_m, diurnal, p_wet, wet_mean, rad_m, rh_m, wind10 = MONTHLY[d.month]
        if scenario == "weak_monsoon" and d.month in (6, 7, 8, 9):
            p_wet *= 0.72
            wet_mean *= 0.80
        # Markov rain occurrence matched to monthly p_wet
        p = p_wet + PERSIST * ((1.0 if wet_yesterday else 0.0) - p_wet)
        p = float(np.clip(p, 0.01, 0.97))
        wet = rng.random() < p
        if wet:
            # gamma amount: shape 0.7 gives many small, few large (matches percentiles roughly)
            amt = rng.gamma(shape=0.7, scale=wet_mean / 0.7)
            # cyclone-like event: Oct-Nov (and rare May), heavy rain day
            p_cyc = 0.012 if d.month in (10, 11) else (0.004 if d.month == 5 else 0.0)
            if rng.random() < p_cyc:
                amt += rng.uniform(70, 170)
            rain[i] = amt
        wet_yesterday = wet
        temp_anom = 0.6 * temp_anom + rng.normal(0, 0.9)
        tmean = tmean_m + temp_anom - (1.2 if wet else 0.0)
        tmax[i] = tmean + diurnal / 2 + rng.normal(0, 0.5)
        tmin[i] = tmean - diurnal / 2 + rng.normal(0, 0.5)
        rh[i] = np.clip(rh_m + (8 if wet else -4) + rng.normal(0, 4), 45, 98)
        rad[i] = max(rad_m * (0.55 if wet else 1.05) * rng.normal(1, 0.12), 4.0)
        # daily max wind km/h -> mean wind at 2m (m/s): mean~0.55*max, u2=0.748*u10
        u2[i] = max(wind10 * 0.55 / 3.6 * 0.748 * rng.normal(1, 0.25), 0.5)
    et0 = np.array([et0_fao56(tmax[i], tmin[i], rh[i], u2[i], rad[i], dates[i].day_of_year)
                    for i in range(n_days)])
    # Forecasts with realistic error: multiplicative lognormal + false-alarm drizzle.
    fc24 = np.zeros(n_days); fc48 = np.zeros(n_days)
    for i in range(n_days):
        for horizon, arr in ((1, fc24), (2, fc48)):
            actual = rain[i + horizon] if i + horizon < n_days else 0.0
            err = np.exp(rng.normal(0, 0.55))
            fc = actual * err
            if actual < 1 and rng.random() < 0.18:
                fc += rng.uniform(2, 12)      # false alarm
            if actual >= 10 and rng.random() < 0.15:
                fc *= 0.25                     # missed heavy rain
            arr[i] = fc
    return pd.DataFrame(dict(date=dates, rain=rain, tmax=tmax, tmin=tmin,
                             tmean=(tmax + tmin) / 2, rh=rh, u2=u2, rad=rad,
                             et0=et0, fc24=fc24, fc48=fc48))


def make_farm(rng, season, scenario):
    """Random farm + canal parameters."""
    soil = rng.choice(list(SOILS), p=[0.55, 0.30, 0.15])
    # canal rotation: on/off blocks; rabi and weak-monsoon = scarcer canal
    if season == "kharif":
        on_days, off_days = rng.integers(4, 8), rng.integers(3, 7)
        reliability = rng.uniform(0.75, 0.95)
    else:
        on_days, off_days = rng.integers(3, 6), rng.integers(5, 10)
        reliability = rng.uniform(0.6, 0.85)
    if scenario == "weak_monsoon":
        off_days = int(off_days * 1.6) + 2
        reliability *= 0.85
    return dict(
        soil=soil,
        percolation=SOILS[soil] * rng.uniform(0.8, 1.25),
        acres=float(rng.uniform(0.5, 3.0)),
        pump_lps=float(rng.uniform(8, 20)),          # discharge at season start
        canal_on=int(on_days), canal_off=int(off_days),
        canal_phase=int(rng.integers(0, on_days + off_days)),
        canal_reliability=float(reliability),
        canal_flow_mm=float(rng.uniform(20, 40)),    # max canal inflow mm/day when open
        duration=int(rng.integers(120, 151)),        # variety duration, days
    )


def canal_expected(farm, day_index):
    """Scheduled canal availability (what farmer is told)."""
    cyc = farm["canal_on"] + farm["canal_off"]
    return ((day_index + farm["canal_phase"]) % cyc) < farm["canal_on"]


def pump_minutes_for(deficit_mm, farm, discharge_factor=1.0):
    if deficit_mm <= 0:
        return 0.0
    vol_m3 = deficit_mm / 1000.0 * farm["acres"] * ACRE_M2
    q_m3_min = farm["pump_lps"] * discharge_factor * 60 / 1000.0
    return vol_m3 / q_m3_min


def run_season(weather, farm, season, scenario, policy, rng, start_dat=-10, outage_days=()):
    """
    outage_days: day indices with no electricity (borewell pump unavailable).
    Advice is still computed (advised_minutes); actual pumping is forced to 0.
    Simulate one farm-season. policy(ctx) -> pump_minutes decided that morning.
    ctx exposes state and information available to the decision-maker;
    ctx['true_storage'] is present for rule policies that use perfect knowledge
    and for outcome accounting — ML features must NOT use it (enforced in train_model).
    Returns daily DataFrame.
    """
    n = len(weather)
    W = {c: weather[c].values for c in weather.columns}
    storage = -80.0   # dry soil before puddling: saturation deficit
    rows = []
    days_since_pump = 99
    days_since_irrig = 99
    for i in range(n):
        dat = start_dat + i
        stage = stage_of(dat, farm["duration"])
        sp = STAGES[stage]
        w = {c: W[c][i] for c in W}
        # pump discharge falls as water table drops late in dry season
        discharge_factor = 1.0 - 0.25 * max(0.0, (dat / farm["duration"]) - 0.5) * 2 \
            if season == "rabi" or scenario == "weak_monsoon" else 1.0
        canal_exp_today = canal_expected(farm, i)
        canal_exp_tomorrow = canal_expected(farm, i + 1)
        canal_actual = canal_exp_today and (rng.random() < farm["canal_reliability"])
        ctx = dict(
            i=i, dat=dat, stage=stage, season=season, scenario=scenario, date=w["date"],
            true_storage=storage, target=sp["target"], trigger=sp["trigger"],
            fc24=w["fc24"], fc48=w["fc48"], et0=w["et0"], tmean=w["tmean"],
            canal_exp_today=canal_exp_today, canal_exp_tomorrow=canal_exp_tomorrow,
            canal_actual=canal_actual, farm=farm,
            days_since_pump=days_since_pump, days_since_irrig=days_since_irrig,
            discharge_factor=discharge_factor,
            pump_available=(i not in outage_days),
            rain_hist=W["rain"][max(0, i - 14):i],
        )
        advised_minutes = min(float(policy(ctx)), 600.0)  # cap: 10 h pumping/day
        minutes = advised_minutes if ctx["pump_available"] else 0.0
        pumped_mm = minutes * (farm["pump_lps"] * discharge_factor * 60 / 1000.0) \
            / (farm["acres"] * ACRE_M2) * 1000.0
        # canal inflow: farmer opens inlet if canal actually running and field below target
        canal_mm = 0.0
        if canal_actual and stage != "maturity":
            need = max(sp["target"] - storage, 0.0)
            canal_mm = min(need, farm["canal_flow_mm"])
        # water balance
        etc = sp["kc"] * w["et0"]
        if storage < 0:  # drying soil: ET falls as deficit deepens
            etc *= max(0.35, 1.0 + storage / 160.0)
        perc = farm["percolation"] if storage > 0 else 0.0
        storage_before = storage
        storage = storage + w["rain"] + canal_mm + pumped_mm - etc - perc
        runoff = max(storage - BUND_MM, 0.0)
        storage = min(storage, BUND_MM)
        stress = storage < sp["stress"]
        rows.append(dict(
            day=i, date=w["date"], dat=dat, stage=stage, season=season, scenario=scenario,
            rain=w["rain"], fc24=w["fc24"], fc48=w["fc48"], et0=w["et0"], tmean=w["tmean"],
            storage_start=storage_before, storage_end=storage,
            pump_minutes=minutes, advised_minutes=advised_minutes,
            pump_available=int(ctx["pump_available"]),
            pumped_mm=pumped_mm, canal_mm=canal_mm, perc_mm=perc,
            canal_exp_today=int(canal_exp_today), canal_exp_tomorrow=int(canal_exp_tomorrow),
            canal_actual=int(canal_actual), runoff_mm=runoff, etc_mm=etc,
            stress=int(stress), days_since_pump=days_since_pump,
            days_since_irrig=days_since_irrig,
            acres=farm["acres"], pump_lps=farm["pump_lps"] * discharge_factor,
            soil=farm["soil"], percolation=farm["percolation"],
        ))
        days_since_pump = 0 if minutes > 0 else days_since_pump + 1
        days_since_irrig = 0 if (minutes > 0 or canal_mm > 1) else days_since_irrig + 1
    return pd.DataFrame(rows)


# ---------------- policies ----------------

def smart_policy(ctx):
    """Product recommendation rule: AWD-aware thresholds, uses forecast + canal
    schedule (both imperfect), perfect knowledge of own field storage is NOT
    assumed for the skip logic beyond the trigger check the farmer could see.
    (In the ML dataset this rule generates labels; the ML model must predict it
    from realistic features without true storage.)"""
    if ctx["stage"] == "maturity":
        return 0.0
    storage, target, trigger = ctx["true_storage"], ctx["target"], ctx["trigger"]
    if storage >= trigger:
        return 0.0
    deficit = target - storage
    critical = ctx["stage"] in ("panicle_init", "flowering") and storage < 5
    # defer if rain forecast covers most of deficit and not critical
    if not critical and ctx["fc24"] + 0.6 * ctx["fc48"] >= 0.8 * deficit:
        return 0.0
    # defer if canal expected today/tomorrow and storage not critical
    if not critical and (ctx["canal_exp_today"] or ctx["canal_exp_tomorrow"]) \
            and storage > trigger - 25:
        return 0.0
    return pump_minutes_for(deficit, ctx["farm"], ctx["discharge_factor"])


def habit_policy(ctx):
    """Continuous-flooding habit: keep ~5 cm standing water, pump whenever
    below 4 cm, ignore forecast and canal schedule."""
    if ctx["stage"] == "maturity":
        return 0.0
    if ctx["true_storage"] >= 40:
        return 0.0
    return pump_minutes_for(60 - ctx["true_storage"], ctx["farm"], ctx["discharge_factor"])


def awd_perfect_policy(ctx):
    """Upper bound: same thresholds as smart, but perfect rain/canal foresight.
    Implemented via ctx override in train_model by swapping fc/canal fields."""
    return smart_policy(ctx)


def generate_dataset(n_seasons=2000, seed=42):
    """Generate labelled farm-seasons under the smart policy."""
    rng = np.random.default_rng(seed)
    frames = []
    for s in range(n_seasons):
        season = "kharif" if s % 2 == 0 else "rabi"
        scenario = "weak_monsoon" if rng.random() < 0.35 else "normal"
        farm = make_farm(rng, season, scenario)
        if season == "kharif":
            transplant = pd.Timestamp("2026-06-15") + pd.Timedelta(days=int(rng.integers(0, 35)))
        else:
            transplant = pd.Timestamp("2026-12-15") + pd.Timedelta(days=int(rng.integers(0, 35)))
        n_days = farm["duration"] + 10
        weather = generate_weather(rng, transplant - pd.Timedelta(days=10), n_days, scenario)
        df = run_season(weather, farm, season, scenario, smart_policy, rng)
        df["farm_id"] = s
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    df = generate_dataset(200, seed=1)
    print(df.groupby(["season", "scenario"]).agg(
        days=("day", "count"), pump_days=("pump_minutes", lambda x: (x > 0).mean()),
        mean_minutes=("pump_minutes", "mean"), rain=("rain", "mean"),
        stress=("stress", "mean")).round(3))


# ---------------- advisory layer (farmer-facing) ----------------

def advisory_flags(ctx):
    """Safety/situation flags on top of the pump-minutes decision.
    Flood: deep ponding or heavy rain forecast -> skip + drainage warning.
    Drought: storage far below trigger with no canal/rain relief expected.
    Outage: pump unavailable (power cut) -> advice is deferred, stress tracked."""
    storage = ctx["true_storage"]
    return dict(
        flood_warning=bool(storage > 100 or ctx["fc24"] > 60),
        drainage_advice=bool(storage > 100),
        drought_alert=bool(storage < ctx["trigger"] - 40
                           and ctx["fc24"] + ctx["fc48"] < 5
                           and not ctx["canal_exp_today"]
                           and not ctx["canal_exp_tomorrow"]),
        pump_unavailable=bool(not ctx.get("pump_available", True)),
        critical_stage=bool(ctx["stage"] in ("panicle_init", "flowering")),
    )


def farmer_message(ctx, minutes):
    """Truthful EN + Telugu message for a decision. minutes = advised pump minutes."""
    flags = advisory_flags(ctx)
    m = int(round(minutes))
    if flags["flood_warning"]:
        return ("Do not pump. Field has excess water / heavy rain expected — "
                "open the outlet and drain excess water to protect the crop.",
                "పంపు వేయకండి. పొలంలో నీరు ఎక్కువగా ఉంది / భారీ వర్షం వచ్చే అవకాశం ఉంది — "
                "పంటను కాపాడటానికి అవుట్‌లెట్ తెరిచి అదనపు నీటిని బయటకు వదలండి.")
    if flags["pump_unavailable"]:
        if minutes > 0:
            return (f"No power for the pump today. Field needs about {m} minutes of pumping — "
                    "run the pump first when power returns"
                    + ("; flowering stage, do not delay." if flags["critical_stage"] else "."),
                    f"ఈరోజు పంపుకు కరెంటు లేదు. పొలానికి సుమారు {m} నిమిషాల పంపు నీరు అవసరం — "
                    "కరెంటు వచ్చిన వెంటనే ముందు పంపు నడపండి"
                    + ("; పూత దశ, ఆలస్యం చేయకండి." if flags["critical_stage"] else "."))
        return ("No power for the pump today, but water level is sufficient. No action needed.",
                "ఈరోజు పంపుకు కరెంటు లేదు, కానీ నీటి మట్టం సరిపోతుంది. ఏమీ చేయవలసిన అవసరం లేదు.")
    if minutes > 0:
        extra_en = " Flowering stage — do not let the field dry." if flags["critical_stage"] else ""
        extra_te = " పూత దశ — పొలం ఎండిపోనివ్వకండి." if flags["critical_stage"] else ""
        if flags["drought_alert"]:
            return (f"Water is critically low and no rain/canal relief expected. "
                    f"Run pump {m} minutes today to protect the crop.{extra_en}",
                    f"నీరు చాలా తక్కువగా ఉంది, వర్షం/కాలువ నీరు వచ్చే అవకాశం లేదు. "
                    f"పంటను కాపాడటానికి ఈరోజు పంపు {m} నిమిషాలు నడపండి.{extra_te}")
        return (f"Run pump {m} minutes today to restore water level.{extra_en}",
                f"నీటి మట్టం పెంచడానికి ఈరోజు పంపు {m} నిమిషాలు నడపండి.{extra_te}")
    # skip reasons
    if ctx["fc24"] + 0.6 * ctx["fc48"] >= 8:
        return ("Skip pumping today — rain expected. Water level is enough for now.",
                "ఈరోజు పంపు వేయకండి — వర్షం వచ్చే అవకాశం ఉంది. ప్రస్తుతానికి నీటి మట్టం సరిపోతుంది.")
    if ctx["canal_exp_today"] or ctx["canal_exp_tomorrow"]:
        return ("Skip pumping today — canal water expected. Save pump hours.",
                "ఈరోజు పంపు వేయకండి — కాలువ నీరు వచ్చే అవకాశం ఉంది. పంపు గంటలు ఆదా చేయండి.")
    return ("Skip pumping today — water level is sufficient.",
            "ఈరోజు పంపు వేయకండి — నీటి మట్టం సరిపోతుంది.")
