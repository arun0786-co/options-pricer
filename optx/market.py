"""Option chain snapshot and cleaning.

    python -m optx.market            # saves snapshot/chain.csv and snapshot/meta.json

The chain is S&P 500 index options (European, cash settled) from Yahoo Finance. The
analysis reads only the snapshot.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import black

MIN_DAYS, MAX_DAYS = 7, 400


def fetch(symbol="^SPX", out_dir="snapshot", max_expiries=8):
    import yfinance as yf

    t = yf.Ticker(symbol)
    now = pd.Timestamp.now(tz="UTC")
    spot = float(t.history(period="1d")["Close"].iloc[-1])
    # standard monthly contracts expire on the third friday; they are the liquid ones
    monthly = [e for e in t.options if pd.Timestamp(e).weekday() == 4 and 15 <= pd.Timestamp(e).day <= 21
               and MIN_DAYS <= (pd.Timestamp(e, tz="UTC") - now).days <= MAX_DAYS][:max_expiries]
    frames = []
    for e in monthly:
        ch = t.option_chain(e)
        for cp, df in ((1, ch.calls), (-1, ch.puts)):
            d = df[["strike", "bid", "ask", "lastPrice", "volume", "openInterest"]].copy()
            d["cp"], d["expiry"] = cp, e
            frames.append(d)
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    pd.concat(frames).to_csv(out / "chain.csv", index=False)
    (out / "meta.json").write_text(json.dumps({"symbol": symbol, "spot": spot, "asof": now.isoformat(),
                                               "source": "Yahoo Finance option chain"}, indent=1))
    print(f"saved {sum(len(f) for f in frames)} quotes, {len(monthly)} expiries, spot {spot:.2f}")


def load(snapshot="snapshot"):
    chain = pd.read_csv(Path(snapshot) / "chain.csv")
    meta = json.loads((Path(snapshot) / "meta.json").read_text())
    return chain, meta


def implied_forward(calls: pd.DataFrame, puts: pd.DataFrame, spot: float, band=0.05) -> tuple:
    """Forward price and discount factor from put-call parity: C - P = D * (F - K).

    A straight line through C - P against K for strikes near the money has slope -D and
    crosses zero at F. This takes rates and dividends from the option market itself.
    """
    m = calls.merge(puts, on="strike", suffixes=("_c", "_p"))
    m = m[(m.strike > spot * (1 - band)) & (m.strike < spot * (1 + band))]
    if len(m) < 5:
        raise ValueError("not enough strikes near the money to imply a forward")
    slope, intercept = np.polyfit(m.strike, m.mid_c - m.mid_p, 1)
    return float(-intercept / slope), float(-slope)


def clean(chain: pd.DataFrame, meta: dict, max_spread=0.25, k_range=(-0.35, 0.20)) -> pd.DataFrame:
    """Usable quotes with implied volatility.

    Keeps two-sided quotes with a relative spread under max_spread, uses the mid price,
    and takes out-of-the-money options only (puts below the forward, calls above), which
    are the liquid side and the least sensitive to the forward estimate.
    """
    asof = pd.Timestamp(meta["asof"])
    c = chain[(chain.bid > 0) & (chain.ask > chain.bid)].copy()
    c["mid"] = 0.5 * (c.bid + c.ask)
    c = c[(c.ask - c.bid) / c.mid < max_spread]
    rows = []
    for expiry, g in c.groupby("expiry"):
        # index options settle on the morning of expiry; 13:30 utc is the new york open
        T = (pd.Timestamp(expiry + " 13:30", tz="UTC") - asof).total_seconds() / (365 * 24 * 3600)
        F, D = implied_forward(g[g.cp == 1], g[g.cp == -1], meta["spot"])
        otm = g[((g.cp == 1) & (g.strike >= F)) | ((g.cp == -1) & (g.strike < F))].copy()
        otm["k"] = np.log(otm.strike / F)
        otm = otm[(otm.k > k_range[0] * np.sqrt(max(T, 0.08) / 0.25)) & (otm.k < k_range[1] * np.sqrt(max(T, 0.08) / 0.25))]
        otm["iv"] = [black.implied_vol(mid / D, F, K, T, cp) for mid, K, cp in zip(otm.mid, otm.strike, otm.cp)]
        otm["iv_bid"] = [black.implied_vol(b / D, F, K, T, cp) for b, K, cp in zip(otm.bid, otm.strike, otm.cp)]
        otm["iv_ask"] = [black.implied_vol(a / D, F, K, T, cp) for a, K, cp in zip(otm.ask, otm.strike, otm.cp)]
        otm["T"], otm["F"], otm["D"] = T, F, D
        rows.append(otm.dropna(subset=["iv"]))
    return pd.concat(rows).sort_values(["T", "strike"]).reset_index(drop=True)


if __name__ == "__main__":
    fetch()
