import numpy as np
import pandas as pd


def battery_status(soh, eol):
    """soh and eol in the same unit (percent). Returns (label, level)."""
    if soh >= eol + 10:
        return "Healthy", "good"
    if soh > eol:
        return "Degrading", "warn"
    return "Replace now (end of life reached)", "bad"


def estimate_rul(cycles, soh, eol, windows=(20, 40, 80), max_rul=1000):
    """
    Estimate remaining useful life (in cycles) by extending the recent SOH trend
    until it reaches the end-of-life threshold `eol` (same unit as soh, e.g. percent).

    Three trend lines are fitted on the last 20 / 40 / 80 cycles. The middle one is the
    estimate, and the spread between them gives a range.

    Returns a dict with "status":
      too_short  -> fewer than 10 cycles, can't see a trend
      past_eol   -> SOH already below the threshold (RUL = 0)
      no_trend   -> SOH is not falling (or end of life is > max_rul cycles away)
      ok         -> rul, low, high, eol_cycle, slope, intercept
    """
    cycles = np.asarray(cycles, dtype=float)
    n = len(cycles)
    if n < 10:
        return {"status": "too_short"}

    smooth = pd.Series(soh).rolling(5, center=True, min_periods=1).median().to_numpy()  # remove noise spikes

    if smooth[-1] <= eol:
        above = np.where(smooth > eol)[0]                    # last time it was still above the threshold
        first_cross = float(cycles[above[-1] + 1]) if len(above) else float(cycles[0])
        return {"status": "past_eol", "rul": 0.0, "low": 0.0, "high": 0.0, "eol_cycle": first_cross}

    fits = []
    for w in sorted({min(w, n) for w in windows}):          # distinct window sizes only
        if w < 8:
            continue
        slope, intercept = np.polyfit(cycles[-w:], smooth[-w:], 1)
        if slope < -1e-4:                                   # SOH is actually falling
            eol_cycle = (eol - intercept) / slope
            fits.append((max(eol_cycle - cycles[-1], 0.0), eol_cycle, slope, intercept))

    if not fits:
        return {"status": "no_trend"}

    fits.sort()
    rul, eol_cycle, slope, intercept = fits[len(fits) // 2]   # middle estimate
    if rul > max_rul:
        return {"status": "no_trend"}
    return {"status": "ok", "rul": rul, "low": fits[0][0], "high": fits[-1][0],
            "eol_cycle": eol_cycle, "slope": slope, "intercept": intercept, "n_fits": len(fits)}
