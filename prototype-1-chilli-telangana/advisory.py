"""Farmer-facing advisory layer on top of pump-minutes prediction.

Handles extreme scenarios the ML model alone does not:
- flood: extreme recent/forecast rain -> skip + drainage warning
- severe drought: deep depletion, no rain -> survival irrigation priority
- power outage: pump unavailable -> no irrigation possible, track stress,
  recovery irrigation (split over days) when power returns
"""

FLOOD_RAIN_3D = 100.0     # mm in 3 days
FLOOD_FC_48H = 60.0       # mm forecast in 48h
MAX_MINUTES_DAY = 720.0


def advise(predicted_minutes, fc_rain_48h=0.0, rain_3d=0.0,
           dr=None, raw=None, power_available=True,
           outage_days=0):
    """Return dict: action, minutes, warning, message_en, message_te."""
    if not power_available:
        return dict(
            action="power_outage", minutes=0.0,
            warning=f"No power for {outage_days} day(s); crop stress accumulating.",
            message_en=("No electricity — pump cannot run today. "
                        "Mulch/cover soil if possible to reduce evaporation. "
                        "We will plan recovery irrigation when power returns."),
            message_te="విద్యుత్ లేదు — ఈరోజు పంపు నడపలేము. విద్యుత్ వచ్చినప్పుడు నీరు పెడదాం.")

    if rain_3d >= FLOOD_RAIN_3D or fc_rain_48h >= FLOOD_FC_48H:
        return dict(
            action="flood_skip", minutes=0.0,
            warning="Flood risk: soil saturated, ensure field drainage.",
            message_en=("Do NOT irrigate — heavy rain / saturated soil. "
                        "Open field drainage channels to avoid root rot."),
            message_te="నీరు పెట్టవద్దు — భారీ వర్షం, నేల నిండిపోయింది. నీటి కాలువలు తెరవండి.")

    minutes = max(0.0, min(float(predicted_minutes), MAX_MINUTES_DAY))

    if dr is not None and raw is not None and dr > 1.5 * raw and fc_rain_48h < 5:
        # severe drought: prioritise survival irrigation, cap per day
        return dict(
            action="drought_survival", minutes=max(minutes, 60.0),
            warning="Severe drought stress; survival irrigation prioritised.",
            message_en=(f"Severe dry stress — run pump {max(minutes,60.0):.0f} "
                        "minutes today even if water is scarce. "
                        "Prioritise flowering/fruiting rows."),
            message_te="తీవ్రమైన నీటి ఒత్తిడి — ఈరోజు తప్పకుండా నీరు పెట్టండి.")

    if outage_days >= 3 and minutes > 0:
        # recovery after outage: split refill, don't waterlog in one go
        rec = min(minutes, 360.0)
        return dict(
            action="recovery", minutes=rec,
            warning=f"Recovery irrigation after {outage_days}-day outage; split over 2 days.",
            message_en=(f"Power is back. Run pump {rec:.0f} minutes today, "
                        "rest tomorrow — avoid waterlogging stressed roots."),
            message_te=f"విద్యుత్ వచ్చింది. ఈరోజు పంపు {rec:.0f} నిమిషాలు నడపండి, మిగతాది రేపు.")

    if minutes < 15:
        if fc_rain_48h > 8:
            return dict(action="skip_rain", minutes=0.0, warning="",
                        message_en=(f"Skip irrigation today — rain expected "
                                    f"(~{fc_rain_48h:.0f} mm in 2 days). "
                                    "Soil moisture is enough for now."),
                        message_te="ఈరోజు నీరు పెట్టవద్దు — వర్షం వచ్చే అవకాశం ఉంది. నేలలో తేమ సరిపోతుంది.")
        return dict(action="skip", minutes=0.0, warning="",
                    message_en="No irrigation needed today. Check again tomorrow.",
                    message_te="ఈరోజు నీరు అవసరం లేదు. రేపు మళ్లీ చూడండి.")

    return dict(action="irrigate", minutes=minutes, warning="",
                message_en=(f"Run the pump {minutes:.0f} minutes this morning. "
                            "Crop needs water, no good rain expected."),
                message_te=f"ఈరోజు ఉదయం పంపు {minutes:.0f} నిమిషాలు నడపండి. పంటకు నీరు అవసరం, వర్షం లేదు.")
