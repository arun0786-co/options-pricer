import numpy as np
import pandas as pd
import pytest

from optx import black, market, svi

TRUE = svi.Slice(a=0.01, b=0.08, rho=-0.6, m=0.02, s=0.12)
K_GRID = np.linspace(-0.4, 0.3, 41)


def test_fit_recovers_known_parameters():
    sl, rmse = svi.fit(K_GRID, TRUE.w(K_GRID))
    assert rmse < 1e-8
    assert np.allclose(svi.params(sl), svi.params(TRUE), atol=1e-4)


def test_fit_is_stable_under_noise():
    rng = np.random.default_rng(0)
    w = TRUE.w(K_GRID) * (1 + rng.normal(0, 0.01, len(K_GRID)))
    sl, rmse = svi.fit(K_GRID, w)
    assert np.max(np.abs(sl.w(K_GRID) / TRUE.w(K_GRID) - 1)) < 0.02


def test_derivatives_match_finite_differences():
    h = 1e-5
    assert np.allclose(TRUE.dw(K_GRID), (TRUE.w(K_GRID + h) - TRUE.w(K_GRID - h)) / (2 * h), atol=1e-8)
    assert np.allclose(TRUE.d2w(K_GRID), (TRUE.w(K_GRID + h) - 2 * TRUE.w(K_GRID) + TRUE.w(K_GRID - h)) / h**2, atol=1e-4)


def test_density_integrates_to_one():
    # g(k) / sqrt(2 pi w) * exp(-d2^2 / 2) is the risk-neutral density of log-moneyness
    k = np.linspace(-3, 3, 20001)
    w = TRUE.w(k)
    d2 = -k / np.sqrt(w) - np.sqrt(w) / 2
    dens = TRUE.g(k) / np.sqrt(2 * np.pi * w) * np.exp(-d2**2 / 2)
    assert np.sum(dens) * (k[1] - k[0]) == pytest.approx(1.0, abs=2e-3)


def test_butterfly_check_passes_a_sane_slice_and_flags_a_bad_one():
    assert len(svi.butterfly_violations(TRUE, np.linspace(-1.5, 1.5, 301))) == 0
    # the example of butterfly arbitrage from Gatheral and Jacquier (2014), section 5.1
    bad = svi.Slice(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, s=0.4153)
    assert len(svi.butterfly_violations(bad, np.linspace(-1.5, 1.5, 301))) > 0


def test_calendar_check():
    far = svi.Slice(TRUE.a * 2, TRUE.b * 1.5, TRUE.rho, TRUE.m, TRUE.s)
    assert len(svi.calendar_violations(TRUE, far, K_GRID)) == 0
    assert len(svi.calendar_violations(far, TRUE, K_GRID)) == len(K_GRID)


def test_forward_from_put_call_parity():
    F, D, T, spot = 5050.0, 0.97, 0.5, 5000.0
    strikes = np.arange(4700, 5300, 25.0)
    calls = pd.DataFrame({"strike": strikes, "mid": D * black.black76(F, strikes, T, 0.2, 1)})
    puts = pd.DataFrame({"strike": strikes, "mid": D * black.black76(F, strikes, T, 0.2, -1)})
    f, d = market.implied_forward(calls, puts, spot)
    assert f == pytest.approx(F, rel=1e-9) and d == pytest.approx(D, rel=1e-9)


def test_clean_recovers_the_volatility_it_was_built_from():
    # a synthetic chain priced off a known smile; cleaning must give that smile back
    F, D, spot = 5050.0, 0.98, 5000.0
    asof = pd.Timestamp("2026-01-02 15:00", tz="UTC")
    expiry = "2026-07-17"
    T = (pd.Timestamp(expiry + " 13:30", tz="UTC") - asof).total_seconds() / (365 * 24 * 3600)
    strikes = np.arange(3800, 6000, 50.0)
    vol = TRUE.vol(np.log(strikes / F), T)
    rows = []
    for cp in (1, -1):
        mid = D * black.black76(F, strikes, T, vol, cp)
        rows.append(pd.DataFrame({"strike": strikes, "bid": mid * 0.995, "ask": mid * 1.005, "lastPrice": mid,
                                  "volume": 1, "openInterest": 1, "cp": cp, "expiry": expiry}))
    q = market.clean(pd.concat(rows), {"spot": spot, "asof": asof.isoformat()})
    assert len(q) > 20
    assert np.allclose(q.iv, TRUE.vol(q.k, T), atol=2e-4)
    assert (q.iv_bid <= q.iv).all() and (q.iv <= q.iv_ask).all()


def test_penalised_fit_removes_wing_arbitrage():
    # quotes from an arbitrageable slice, seen only near the money: a free fit reproduces
    # the arbitrage outside the quotes, the penalised fit does not
    bad = svi.Slice(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, s=0.4153)
    k = np.linspace(-0.2, 0.2, 41)
    wide = np.linspace(-1.5, 1.5, 301)
    free, _ = svi.fit(k, bad.w(k))
    safe, rmse = svi.fit(k, bad.w(k), no_arbitrage_grid=wide)
    assert len(svi.butterfly_violations(free, wide)) > 0
    assert len(svi.butterfly_violations(safe, wide)) == 0
    assert rmse < 2e-3                                   # still close to the quotes it saw
