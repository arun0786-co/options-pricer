"""Fit one SVI slice per expiry and check the set for static arbitrage."""

import numpy as np
import pandas as pd

from . import svi


WIDE = np.linspace(-1.5, 1.5, 601)   # log-moneyness range on which every slice must have a non-negative density


def build(quotes: pd.DataFrame, min_quotes=12) -> dict:
    """quotes is the output of market.clean. Returns slices, a summary table and the violations found.

    Each expiry is fitted twice: once freely, to drop quotes more than 1 vol point (or 8
    times the median error) off the curve, and once with the no-arbitrage penalty.
    """
    slices, rows, dropped = {}, [], []
    for expiry, g in quotes.groupby("expiry", sort=False):
        if len(g) < min_quotes:
            continue
        T = float(g["T"].iloc[0])
        # first pass without constraints, to find bad quotes and to measure what the constraint costs
        free, _ = svi.fit(g.k.to_numpy(), g.iv.to_numpy() ** 2 * T)
        err = (free.vol(g.k.to_numpy(), T) - g.iv).abs()
        keep = err <= max(0.01, 8 * float(err.median()))
        dropped += list(g.index[~keep])
        g = g[keep]
        w = g.iv.to_numpy() ** 2 * T
        free, _ = svi.fit(g.k.to_numpy(), w)
        sl, _ = svi.fit(g.k.to_numpy(), w, no_arbitrage_grid=WIDE)
        fit_iv = sl.vol(g.k.to_numpy(), T)
        inside = ((fit_iv >= g.iv_bid.fillna(0)) & (fit_iv <= g.iv_ask.fillna(np.inf))).mean()
        grid = np.linspace(g.k.min(), g.k.max(), 201)
        slices[expiry] = (T, sl)
        rows.append({
            "expiry": expiry, "T": T, "forward": float(g.F.iloc[0]), "discount": float(g.D.iloc[0]), "quotes": len(g),
            "atm_vol": float(sl.vol(0.0, T)),
            "skew": float(sl.dw(0.0) / (2 * np.sqrt(sl.w(0.0) * T))),         # d(vol)/dk at the money
            "rmse_vol_pts": float(np.sqrt(np.mean((fit_iv - g.iv) ** 2)) * 100),
            "max_err_vol_pts": float(np.max(np.abs(fit_iv - g.iv)) * 100),
            "inside_bid_ask": float(inside),
            "butterfly_in_range": len(svi.butterfly_violations(sl, grid)),
            "butterfly_wide": len(svi.butterfly_violations(sl, WIDE)),
            "rmse_unconstrained": float(np.sqrt(np.mean((free.vol(g.k.to_numpy(), T) - g.iv) ** 2)) * 100),
            "butterfly_wide_unconstrained": len(svi.butterfly_violations(free, WIDE)),
            **dict(zip(("a", "b", "rho", "m", "s"), svi.params(sl))),
        })
    table = pd.DataFrame(rows).sort_values("T").reset_index(drop=True)
    # calendar check on the range of log-moneyness that both neighbouring expiries quote
    cal = []
    order = list(table.expiry)
    for near, far in zip(order[:-1], order[1:]):
        qn, qf = quotes[quotes.expiry == near], quotes[quotes.expiry == far]
        grid = np.linspace(max(qn.k.min(), qf.k.min()), min(qn.k.max(), qf.k.max()), 201)
        bad = svi.calendar_violations(slices[near][1], slices[far][1], grid)
        cal.append({"near": near, "far": far, "violations": len(bad), "share_of_grid": len(bad) / len(grid)})
    table["rate"] = -np.log(table.discount) / table["T"]
    return {"slices": slices, "table": table, "calendar": pd.DataFrame(cal), "dropped": dropped}


def vol(surface: dict, k: float, T: float) -> float:
    """Implied volatility at any (k, T): linear interpolation of total variance between expiries."""
    t = surface["table"]
    ts = t["T"].to_numpy()
    ws = np.array([surface["slices"][e][1].w(k) for e in t.expiry])
    if T <= ts[0]:
        return float(np.sqrt(ws[0] / ts[0]))
    if T >= ts[-1]:
        return float(np.sqrt(ws[-1] / ts[-1]))
    return float(np.sqrt(np.interp(T, ts, ws) / T))
