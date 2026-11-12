"""Run everything on the snapshot and write results/: figures, tables and report.md."""

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import barrier, black, market, mc, surface, tree

ACCENT, DARK, GREY, LIGHT = "#b3261e", "#222222", "#8a8a8a", "#d9d9d9"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight", "text.color": DARK, "axes.labelcolor": DARK,
                     "axes.edgecolor": DARK, "xtick.color": DARK, "ytick.color": DARK, "axes.titlesize": 9})


def md_table(df: pd.DataFrame, fmt: dict) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(fmt.get(c, "{}").format(v) for c, v in zip(df.columns, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head] + body)


def fig_smiles(quotes, surf, out):
    t = surf["table"]
    n = len(t)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 2.6 * rows), squeeze=False, layout="constrained")
    for ax, (_, r) in zip(axes.ravel(), t.iterrows()):
        g = quotes[(quotes.expiry == r.expiry) & ~quotes.index.isin(surf["dropped"])]
        ax.vlines(g.k, g.iv_bid.fillna(g.iv) * 100, g.iv_ask.fillna(g.iv) * 100, color=LIGHT, lw=1)
        ax.plot(g.k, g.iv * 100, ".", color=GREY, ms=2.5)
        kk = np.linspace(g.k.min(), g.k.max(), 200)
        ax.plot(kk, surf["slices"][r.expiry][1].vol(kk, r["T"]) * 100, color=ACCENT, lw=1.2)
        ax.set_title(f"{r.expiry}  ({r['T'] * 365:.0f} days)", loc="left")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("log-moneyness ln(K/F)")
    for ax in axes[:, 0]:
        ax.set_ylabel("implied vol, %")
    fig.savefig(out / "smiles.png")
    plt.close(fig)


def fig_term(surf, out):
    t = surf["table"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(11, 2.6))
    a.plot(t["T"] * 365, t.atm_vol * 100, color=ACCENT, marker="o", ms=3)
    a.set_title("at-the-money vol, %", loc="left")
    b.plot(t["T"] * 365, t["skew"], color=DARK, marker="o", ms=3)
    b.set_title("skew: d(vol)/d(log-moneyness) at the money", loc="left")
    kk = np.linspace(-0.3, 0.15, 200)
    for i, (_, r) in enumerate(t.iterrows()):
        shade = str(0.75 - 0.6 * i / max(len(t) - 1, 1))
        c.plot(kk, surf["slices"][r.expiry][1].w(kk), color=shade, lw=1)
    c.set_title("total variance by expiry (lines must not cross)", loc="left")
    c.set_xlabel("log-moneyness")
    for ax in (a, b):
        ax.set_xlabel("days to expiry")
    fig.savefig(out / "term.png")
    plt.close(fig)


def fig_density(surf, out):
    t = surf["table"]
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    k = np.linspace(-0.6, 0.3, 400)
    for i, (_, r) in enumerate(t.iterrows()):
        sl = surf["slices"][r.expiry][1]
        w = sl.w(k)
        d2 = -k / np.sqrt(w) - np.sqrt(w) / 2
        dens = sl.g(k) / np.sqrt(2 * np.pi * w) * np.exp(-d2**2 / 2)
        ax.plot(k, dens, color=str(0.75 - 0.6 * i / max(len(t) - 1, 1)), lw=1)
    ax.axhline(0, color=ACCENT, lw=0.8)
    ax.set_title("risk-neutral density of log-moneyness implied by each slice", loc="left")
    ax.set_xlabel("ln(S_T / F)")
    fig.savefig(out / "density.png")
    plt.close(fig)


def fig_convergence(case, out):
    S, K, T, r, q, sig = case
    exact = black.price(S, K, T, r, q, sig, -1)
    steps = np.unique(np.round(np.geomspace(10, 2000, 40)).astype(int))
    raw = [abs(tree.price(S, K, T, r, q, sig, -1, steps=int(n)) - exact) for n in steps]
    smooth = [abs(tree.price_smoothed(S, K, T, r, q, sig, -1, steps=int(n)) - exact) for n in steps]
    ns = np.array([2_000, 8_000, 32_000, 128_000, 512_000])
    se_plain = [mc.european(S, K, T, r, q, sig, -1, n=int(n), seed=5, control=False)[1] for n in ns]
    se_cv = [mc.european(S, K, T, r, q, sig, -1, n=int(n), seed=5)[1] for n in ns]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 2.8))
    a.loglog(steps, raw, color=LIGHT, lw=1, label="tree")
    a.loglog(steps, smooth, color=ACCENT, lw=1.2, label="average of n and n+1 steps")
    a.set_title("binomial tree: absolute error against Black-Scholes", loc="left")
    a.set_xlabel("steps")
    a.legend(frameon=False)
    b.loglog(ns, se_plain, color=GREY, marker="o", ms=3, lw=1, label="antithetic only")
    b.loglog(ns, se_cv, color=ACCENT, marker="o", ms=3, lw=1.2, label="antithetic + control variate")
    b.set_title("Monte Carlo: standard error", loc="left")
    b.set_xlabel("paths")
    b.legend(frameon=False)
    fig.savefig(out / "convergence.png")
    plt.close(fig)


def pricing_table(surf, meta) -> tuple:
    """Price a three-month at-the-money-forward contract set with every method, using the fitted surface."""
    t = surf["table"]
    T = 0.25
    r = float(np.interp(T, t["T"], t.rate))
    F = float(np.interp(T, t["T"], t.forward))
    S = meta["spot"]
    q = r - np.log(F / S) / T
    K = round(S / 25) * 25.0
    sig = surface.vol(surf, np.log(K / F), T)
    case = (S, K, T, r, q, sig)
    rows = []

    def timed(f):
        t0 = time.perf_counter()
        v = f()
        return v, (time.perf_counter() - t0) * 1000

    for cp, name in ((1, "call"), (-1, "put")):
        exact = float(black.price(S, K, T, r, q, sig, cp))
        tr, ms_t = timed(lambda: tree.price_smoothed(S, K, T, r, q, sig, cp, steps=1000))
        (m, se), ms_m = timed(lambda: mc.european(S, K, T, r, q, sig, cp, n=400_000, seed=1))
        rows.append([f"European {name}", exact, tr, m, se, ms_t, ms_m])
    am, ms_t = timed(lambda: tree.price_smoothed(S, K, T, r, q, sig, -1, american=True, steps=1000))
    (lsm, se), ms_m = timed(lambda: mc.american_lsm(S, K, T, r, q, sig, -1, steps=50, n=200_000, seed=2))
    rows.append(["American put", np.nan, am, lsm, se, ms_t, ms_m])
    H = round(S * 0.96 / 25) * 25.0
    ex = float(barrier.knock_out(S, K, H, T, r, q, sig, 1))
    (b, se), ms_m = timed(lambda: mc.barrier_out(S, K, H, T, r, q, sig, 1, steps=63, n=200_000, seed=3))
    rows.append([f"Down-and-out call, barrier {H:.0f}, continuous", ex, np.nan, b, se, np.nan, ms_m])
    (bd, se), ms_m = timed(lambda: mc.barrier_out(S, K, H, T, r, q, sig, 1, steps=63, n=200_000, seed=3, bridge=False))
    rows.append([f"Down-and-out call, barrier {H:.0f}, daily", np.nan, np.nan, bd, se, np.nan, ms_m])
    df = pd.DataFrame(rows, columns=["contract", "closed form", "tree", "monte carlo", "mc std error", "tree ms", "mc ms"])
    g = black.greeks(S, K, T, r, q, sig, 1)
    return df, case, g


def run(snapshot="snapshot", out_dir="results", log=print):
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    chain, meta = market.load(snapshot)
    quotes = market.clean(chain, meta)
    surf = surface.build(quotes)
    t, cal = surf["table"], surf["calendar"]
    prices, case, g = pricing_table(surf, meta)
    fig_smiles(quotes, surf, out)
    fig_term(surf, out)
    fig_density(surf, out)
    fig_convergence(case, out)
    t.round(6).to_csv(out / "slices.csv", index=False)
    quotes.round(6).to_csv(out / "quotes_clean.csv", index=False)
    S, K, T, r, q, sig = case
    show = t[["expiry", "T", "forward", "rate", "quotes", "atm_vol", "skew", "rmse_vol_pts", "max_err_vol_pts", "inside_bid_ask",
              "butterfly_wide", "rmse_unconstrained", "butterfly_wide_unconstrained"]].copy()
    show["T"] = show["T"] * 365
    show = show.rename(columns={"T": "days", "rmse_vol_pts": "rmse (vol pts)", "max_err_vol_pts": "max err (vol pts)",
                                "inside_bid_ask": "inside bid-ask", "butterfly_wide": "neg. density points",
                                "rmse_unconstrained": "rmse, free fit", "butterfly_wide_unconstrained": "neg. density points, free fit",
                                "atm_vol": "atm vol"})
    f1 = {"days": "{:.0f}", "forward": "{:,.1f}", "rate": "{:.2%}", "atm vol": "{:.2%}", "skew": "{:.3f}", "rmse (vol pts)": "{:.2f}",
          "max err (vol pts)": "{:.2f}", "inside bid-ask": "{:.0%}", "rmse, free fit": "{:.2f}"}
    f2 = {c: "{:,.3f}" for c in ("closed form", "tree", "monte carlo", "mc std error")} | {"tree ms": "{:.0f}", "mc ms": "{:.0f}"}
    md = [
        "# Option pricing and volatility surface: results", "",
        f"S&P 500 index options, snapshot of {meta['asof'][:16].replace('T', ' ')} UTC, spot {meta['spot']:,.2f}. "
        f"{len(chain):,} quotes downloaded, {len(quotes):,} kept after cleaning, {len(t)} monthly expiries.", "",
        "## Surface", "",
        md_table(show, f1), "",
        "Forward and rate are implied from put-call parity, not taken from a rates curve. Skew is the slope of implied vol "
        "in log-moneyness at the money. \"Inside bid-ask\" is the share of quotes whose fitted vol lies between the bid and ask vols. "
        "Negative density points are counted on 601 points of log-moneyness between -1.5 and 1.5, far beyond the quoted strikes. "
        "The last two columns are the same fit without the no-arbitrage penalty: it matches the quotes slightly better and "
        "implies a negative density just outside them. "
        f"{len(surf['dropped'])} quotes were dropped as outliers against the first-pass fit.", "",
        "![smiles](smiles.png)", "", "![term](term.png)", "",
        "Calendar arbitrage between neighbouring expiries, on the log-moneyness range both quote:", "",
        md_table(cal, {"share_of_grid": "{:.1%}"}), "",
        "![density](density.png)", "",
        "## Pricing methods compared", "",
        f"Three-month contract, strike {K:,.0f}, spot {S:,.2f}, vol {sig:.2%} read from the fitted surface, rate {r:.2%}, dividend yield {q:.2%}.", "",
        md_table(prices.astype(object).fillna(""), {k: _Blank(v) for k, v in f2.items()}), "",
        f"Greeks of the call: delta {g['delta']:.3f}, gamma {g['gamma']:.6f}, vega {g['vega'] / 100:.2f} per vol point, "
        f"theta {g['theta'] / 365:.2f} per day, rho {g['rho'] / 100:.2f} per rate point.", "",
        "![convergence](convergence.png)", "",
    ]
    (out / "report.md").write_text("\n".join(md))
    log(f"wrote {out}/report.md: {len(t)} slices, worst rmse {t.rmse_vol_pts.max():.2f} vol pts, "
        f"negative density points {int(t.butterfly_wide.sum())} (free fit {int(t.butterfly_wide_unconstrained.sum())}), calendar {int(cal.violations.sum())}")
    return surf, prices


class _Blank:
    """Format a number, or leave an empty cell empty."""

    def __init__(self, f):
        self.f = f

    def format(self, v):
        return "" if v == "" else self.f.format(v)
