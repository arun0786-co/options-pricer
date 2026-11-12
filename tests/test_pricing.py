import numpy as np
import pytest

from optx import barrier, black, mc, tree

S, K, T, r, q, sig = 100.0, 105.0, 0.75, 0.05, 0.02, 0.25


def test_known_value():
    # Hull, Options Futures and Other Derivatives, example 15.6: S=42, K=40, r=10%, sigma=20%, T=0.5
    assert black.price(42, 40, 0.5, 0.10, 0.0, 0.20, 1) == pytest.approx(4.76, abs=0.005)
    assert black.price(42, 40, 0.5, 0.10, 0.0, 0.20, -1) == pytest.approx(0.81, abs=0.005)


def test_put_call_parity():
    c, p = black.price(S, K, T, r, q, sig, 1), black.price(S, K, T, r, q, sig, -1)
    assert c - p == pytest.approx(S * np.exp(-q * T) - K * np.exp(-r * T), abs=1e-12)


@pytest.mark.parametrize("cp", [1, -1])
def test_greeks_match_finite_differences(cp):
    g = black.greeks(S, K, T, r, q, sig, cp)
    f = lambda **kw: black.price(**{**dict(S=S, K=K, T=T, r=r, q=q, sigma=sig, cp=cp), **kw})
    h = 1e-4
    assert g["delta"] == pytest.approx((f(S=S + h) - f(S=S - h)) / (2 * h), abs=1e-7)
    assert g["gamma"] == pytest.approx((f(S=S + h) - 2 * f() + f(S=S - h)) / h**2, abs=1e-5)
    assert g["vega"] == pytest.approx((f(sigma=sig + h) - f(sigma=sig - h)) / (2 * h), abs=1e-6)
    assert g["theta"] == pytest.approx(-(f(T=T + h) - f(T=T - h)) / (2 * h), abs=1e-6)
    assert g["rho"] == pytest.approx((f(r=r + h) - f(r=r - h)) / (2 * h), abs=1e-6)


def test_implied_vol_round_trip_and_bounds():
    F, D = S * np.exp((r - q) * T), np.exp(-r * T)
    for cp in (1, -1):
        for vol in (0.05, 0.25, 1.2):
            p = black.black76(F, K, T, vol, cp)
            assert black.implied_vol(p, F, K, T, cp) == pytest.approx(vol, abs=1e-8)
    assert black.price(S, K, T, r, q, sig, 1) == pytest.approx(D * black.black76(F, K, T, sig, 1), abs=1e-12)
    assert np.isnan(black.implied_vol(max(F - K, 0.0) - 0.01, F, K, T, 1))     # below intrinsic
    assert np.isnan(black.implied_vol(F + 1, F, K, T, 1))                       # above the forward


@pytest.mark.parametrize("cp", [1, -1])
def test_tree_converges_to_black_scholes(cp):
    exact = black.price(S, K, T, r, q, sig, cp)
    assert tree.price_smoothed(S, K, T, r, q, sig, cp, steps=1000) == pytest.approx(exact, abs=2e-3)
    err = [abs(tree.price_smoothed(S, K, T, r, q, sig, cp, steps=n) - exact) for n in (50, 800)]
    assert err[1] < err[0]


def test_american_exercise():
    eu_put = black.price(S, K, T, r, q, sig, -1)
    am_put = tree.price(S, K, T, r, q, sig, -1, american=True)
    assert am_put > eu_put + 0.05                                   # early exercise is worth something for a put
    assert am_put >= K - S                                          # never below intrinsic
    # with no dividends an american call is never exercised early
    assert tree.price(S, K, T, r, 0.0, sig, 1, american=True) == pytest.approx(tree.price(S, K, T, r, 0.0, sig, 1), abs=1e-10)


@pytest.mark.parametrize("cp", [1, -1])
def test_monte_carlo_european_within_three_standard_errors(cp):
    exact = black.price(S, K, T, r, q, sig, cp)
    p, se = mc.european(S, K, T, r, q, sig, cp, n=200_000, seed=1)
    assert abs(p - exact) < 3 * se
    _, se_plain = mc.european(S, K, T, r, q, sig, cp, n=200_000, seed=1, control=False)
    assert se < se_plain                                            # the control variate helps


def test_barrier_closed_form_identities():
    H = 90.0
    out, inn = barrier.knock_out(S, K, H, T, r, q, sig, 1), barrier.knock_in(S, K, H, T, r, q, sig, 1)
    assert out + inn == pytest.approx(black.price(S, K, T, r, q, sig, 1))
    assert 0 < out < black.price(S, K, T, r, q, sig, 1)
    assert barrier.knock_out(S, K, 1e-6, T, r, q, sig, 1) == pytest.approx(black.price(S, K, T, r, q, sig, 1), abs=1e-9)
    assert barrier.knock_out(S + 1e-9, 110.0, S, T, r, q, sig, 1) == pytest.approx(0.0, abs=1e-6)   # barrier at spot
    with pytest.raises(ValueError):
        barrier.knock_in(S, K, 110.0, T, r, q, sig, 1)


def test_monte_carlo_barrier_matches_closed_form_with_bridge():
    H = 90.0
    exact = barrier.knock_out(S, K, H, T, r, q, sig, 1)
    p, se = mc.barrier_out(S, K, H, T, r, q, sig, 1, steps=50, n=200_000, seed=2)
    assert abs(p - exact) < 3 * se
    # watching the barrier only at 50 dates misses crossings, so the option is worth more
    p_disc, se_disc = mc.barrier_out(S, K, H, T, r, q, sig, 1, steps=50, n=200_000, seed=2, bridge=False)
    assert p_disc - exact > 3 * se_disc


def test_up_and_out_put():
    H = 115.0
    exact = barrier.knock_out(S, 100.0, H, T, r, q, sig, -1)
    p, se = mc.barrier_out(S, 100.0, H, T, r, q, sig, -1, steps=50, n=200_000, seed=3)
    assert abs(p - exact) < 3 * se


def test_longstaff_schwartz_close_to_the_tree():
    ref = tree.price_smoothed(S, K, T, r, q, sig, -1, american=True, steps=1000)
    p, se = mc.american_lsm(S, K, T, r, q, sig, -1, steps=50, n=100_000, seed=4)
    # lsm is biased low (a suboptimal exercise rule, 50 exercise dates); allow that plus noise
    assert -0.06 < p - ref < 3 * se
