"""Monte Carlo pricing under geometric Brownian motion.

european        antithetic draws, optional control variate (the discounted stock)
barrier_out     knock-out options, with a Brownian bridge so that discrete steps price a
                continuously monitored barrier
american_lsm    Longstaff-Schwartz least squares for American options
Each returns (price, standard error).
"""

import numpy as np


def _terminal(S, T, r, q, sigma, z):
    return S * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)


def european(S, K, T, r, q, sigma, cp=1, n=200_000, seed=0, control=True):
    z = np.random.default_rng(seed).standard_normal(n // 2)
    st = _terminal(S, T, r, q, sigma, np.concatenate([z, -z]))
    disc = np.exp(-r * T)
    h = n // 2
    # average each antithetic pair first: the two draws of a pair are not independent
    pay = disc * np.maximum(cp * (st - K), 0.0)
    pay = 0.5 * (pay[:h] + pay[h:])
    if control:
        # E[disc * S_T] = S * exp(-qT) exactly. the regression is on pair averages, because
        # pairing already removes the linear part of the payoff and changes the best beta
        c = disc * 0.5 * (st[:h] + st[h:])
        beta = np.cov(pay, c)[0, 1] / np.var(c, ddof=1)
        pay = pay - beta * (c - S * np.exp(-q * T))
    return float(pay.mean()), float(pay.std(ddof=1) / np.sqrt(h))


def paths(S, T, r, q, sigma, steps, n, seed=0):
    rng = np.random.default_rng(seed)
    dt = T / steps
    z = rng.standard_normal((n, steps))
    logs = np.cumsum((r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z, axis=1)
    return S * np.exp(np.concatenate([np.zeros((n, 1)), logs], axis=1))


def barrier_out(S, K, H, T, r, q, sigma, cp=1, steps=50, n=200_000, seed=0, bridge=True):
    """Knock-out option; the barrier is down if H < S and up if H > S.

    With bridge=True each path is weighted by the probability that it did not cross the
    barrier between grid points, which is known in closed form for a Brownian bridge.
    Without it the price is that of a barrier watched only at the grid dates.
    """
    x = paths(S, T, r, q, sigma, steps, n, seed)
    down = H < S
    alive = (x > H).all(axis=1) if down else (x < H).all(axis=1)
    pay = np.maximum(cp * (x[:, -1] - K), 0.0) * alive
    if bridge:
        dt = T / steps
        a, b = np.log(x[:, :-1] / H), np.log(x[:, 1:] / H)
        with np.errstate(over="ignore"):
            cross = np.exp(-2 * a * b / (sigma**2 * dt))      # only meaningful where both ends are on the live side
        survive = np.prod(np.where(alive[:, None], 1 - np.minimum(cross, 1.0), 0.0), axis=1)
        pay = pay * survive
    pay = np.exp(-r * T) * pay
    return float(pay.mean()), float(pay.std(ddof=1) / np.sqrt(n))


def american_lsm(S, K, T, r, q, sigma, cp=-1, steps=50, n=100_000, seed=0, degree=3):
    """Longstaff-Schwartz: regress continuation value on polynomials of the stock price, in-the-money paths only."""
    x = paths(S, T, r, q, sigma, steps, n, seed)
    disc = np.exp(-r * T / steps)
    cash = np.maximum(cp * (x[:, -1] - K), 0.0)
    for t in range(steps - 1, 0, -1):
        cash *= disc
        ex = np.maximum(cp * (x[:, t] - K), 0.0)
        itm = ex > 0
        if itm.sum() > degree + 1:
            coef = np.polynomial.polynomial.polyfit(x[itm, t] / K, cash[itm], degree)
            cont = np.polynomial.polynomial.polyval(x[itm, t] / K, coef)
            stop = ex[itm] > cont
            idx = np.flatnonzero(itm)[stop]
            cash[idx] = ex[idx]
    cash *= disc
    return float(cash.mean()), float(cash.std(ddof=1) / np.sqrt(n))
