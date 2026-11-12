"""Black-Scholes-Merton prices, greeks and implied volatility for European options.

Conventions: S spot, K strike, T years to expiry, r continuously compounded rate, q
continuous dividend yield, sigma annual volatility. cp is +1 for a call, -1 for a put.
Everything is vectorised over numpy arrays.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def d1d2(S, K, T, r, q, sigma):
    v = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / v
    return d1, d1 - v


def price(S, K, T, r, q, sigma, cp=1):
    d1, d2 = d1d2(S, K, T, r, q, sigma)
    return cp * (S * np.exp(-q * T) * norm.cdf(cp * d1) - K * np.exp(-r * T) * norm.cdf(cp * d2))


def greeks(S, K, T, r, q, sigma, cp=1) -> dict:
    """delta, gamma, vega (per 1.00 of vol), theta (per year), rho (per 1.00 of rate)."""
    d1, d2 = d1d2(S, K, T, r, q, sigma)
    dq, dr, pdf = np.exp(-q * T), np.exp(-r * T), norm.pdf(d1)
    return {
        "delta": cp * dq * norm.cdf(cp * d1),
        "gamma": dq * pdf / (S * sigma * np.sqrt(T)),
        "vega": S * dq * pdf * np.sqrt(T),
        "theta": (-S * dq * pdf * sigma / (2 * np.sqrt(T)) - cp * r * K * dr * norm.cdf(cp * d2)
                  + cp * q * S * dq * norm.cdf(cp * d1)),
        "rho": cp * K * T * dr * norm.cdf(cp * d2),
    }


def black76(F, K, T, sigma, cp=1):
    """Undiscounted price of an option on a forward. Multiply by the discount factor."""
    v = sigma * np.sqrt(T)
    d1 = np.log(F / K) / v + 0.5 * v
    return cp * (F * norm.cdf(cp * d1) - K * norm.cdf(cp * (d1 - v)))


def implied_vol(price_undiscounted, F, K, T, cp=1, lo=1e-4, hi=5.0):
    """Volatility at which black76 matches the price. nan if the price is outside no-arbitrage bounds."""
    intrinsic = max(cp * (F - K), 0.0)
    upper = F if cp == 1 else K
    if not (intrinsic < price_undiscounted < upper):
        return np.nan
    f = lambda s: black76(F, K, T, s, cp) - price_undiscounted
    if f(lo) > 0 or f(hi) < 0:
        return np.nan
    return brentq(f, lo, hi, xtol=1e-10)
