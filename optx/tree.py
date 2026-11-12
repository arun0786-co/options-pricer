"""Cox-Ross-Rubinstein binomial tree for European and American options."""

import numpy as np


def price(S, K, T, r, q, sigma, cp=1, american=False, steps=500):
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    if not 0 < p < 1:
        raise ValueError("time step too large for these rates: risk-neutral probability outside (0, 1)")
    disc = np.exp(-r * dt)
    j = np.arange(steps + 1)
    v = np.maximum(cp * (S * u ** (steps - 2 * j) - K), 0.0)     # terminal payoff, top node first
    for n in range(steps - 1, -1, -1):
        v = disc * (p * v[:-1] + (1 - p) * v[1:])
        if american:
            j = np.arange(n + 1)
            v = np.maximum(v, cp * (S * u ** (n - 2 * j) - K))
    return float(v[0])


def price_smoothed(S, K, T, r, q, sigma, cp=1, american=False, steps=500):
    """Average of two adjacent step counts. Removes most of the odd-even oscillation of the tree."""
    return 0.5 * (price(S, K, T, r, q, sigma, cp, american, steps) + price(S, K, T, r, q, sigma, cp, american, steps + 1))
