"""Closed-form prices for continuously monitored single-barrier options (Reiner and Rubinstein, 1991).

Covered: down-and-out and down-and-in calls with the barrier at or below the strike, and
up-and-out and up-and-in puts with the barrier at or above the strike. No rebate. These
are the cases used to check the Monte Carlo pricer.
"""

import numpy as np
from scipy.stats import norm

from . import black


def _knock_in(S, K, H, T, r, q, sigma, cp):
    # eta is +1 for a down barrier (call), -1 for an up barrier (put)
    eta = cp
    v = sigma * np.sqrt(T)
    lam = (r - q + 0.5 * sigma**2) / sigma**2
    y = np.log(H**2 / (S * K)) / v + lam * v
    return cp * (S * np.exp(-q * T) * (H / S) ** (2 * lam) * norm.cdf(eta * y)
                 - K * np.exp(-r * T) * (H / S) ** (2 * lam - 2) * norm.cdf(eta * (y - v)))


def knock_in(S, K, H, T, r, q, sigma, cp=1):
    if cp == 1 and not (H <= K and H < S):
        raise ValueError("call: needs a down barrier at or below the strike")
    if cp == -1 and not (H >= K and H > S):
        raise ValueError("put: needs an up barrier at or above the strike")
    return _knock_in(S, K, H, T, r, q, sigma, cp)


def knock_out(S, K, H, T, r, q, sigma, cp=1):
    """In plus out is the vanilla option."""
    return black.price(S, K, T, r, q, sigma, cp) - knock_in(S, K, H, T, r, q, sigma, cp)
