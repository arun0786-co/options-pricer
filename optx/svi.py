"""SVI parameterisation of one expiry's smile, and static arbitrage checks.

Total implied variance w = sigma^2 * T as a function of log-moneyness k = ln(K / F):

    w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + s^2))        (Gatheral's raw SVI)

A slice is free of butterfly arbitrage when the implied density is non-negative, which is
g(k) >= 0 with g from Gatheral and Jacquier (2014). Two slices are free of calendar
arbitrage when total variance does not fall with maturity at any k.
"""

from dataclasses import astuple, dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass
class Slice:
    a: float
    b: float
    rho: float
    m: float
    s: float

    def w(self, k):
        k = np.asarray(k, dtype=float)
        return self.a + self.b * (self.rho * (k - self.m) + np.sqrt((k - self.m) ** 2 + self.s**2))

    def dw(self, k):
        k = np.asarray(k, dtype=float)
        return self.b * (self.rho + (k - self.m) / np.sqrt((k - self.m) ** 2 + self.s**2))

    def d2w(self, k):
        k = np.asarray(k, dtype=float)
        return self.b * self.s**2 / ((k - self.m) ** 2 + self.s**2) ** 1.5

    def vol(self, k, T):
        return np.sqrt(self.w(k) / T)

    def g(self, k):
        """Proportional to the risk-neutral density; negative means butterfly arbitrage."""
        w, d1, d2 = self.w(k), self.dw(k), self.d2w(k)
        return (1 - k * d1 / (2 * w)) ** 2 - d1**2 / 4 * (1 / w + 0.25) + d2 / 2


def fit(k, w, weights=None, starts=12, seed=0, no_arbitrage_grid=None, penalty=1000.0) -> tuple:
    """Least-squares fit of raw SVI to observed total variances. Returns (Slice, rmse in total variance).

    Bounds keep b >= 0, |rho| < 1, s > 0, and the minimum of the smile non-negative.
    Several random starts, because the problem has local minima.

    If no_arbitrage_grid is given, negative density anywhere on that grid is penalised, so
    the slice stays free of butterfly arbitrage beyond the quoted strikes as well. A plain
    fit can match every quote and still imply a negative density just outside them.
    """
    k, w = np.asarray(k, dtype=float), np.asarray(w, dtype=float)
    wt = np.ones_like(k) if weights is None else np.sqrt(np.asarray(weights, dtype=float))
    rng = np.random.default_rng(seed)
    grid = None if no_arbitrage_grid is None else np.asarray(no_arbitrage_grid, dtype=float)
    no_arbitrage_grid = grid
    lo = [-max(w), 1e-6, -0.999, 2 * k.min(), 1e-4]
    hi = [max(w), 5.0, 0.999, 2 * k.max(), 2.0]

    def resid(p):
        sl = Slice(*p)
        r = (sl.w(k) - w) * wt
        floor = sl.a + sl.b * sl.s * np.sqrt(1 - sl.rho**2)      # minimum total variance of the slice
        r = np.append(r, 1e3 * min(floor, 0.0))
        if no_arbitrage_grid is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                g = np.nan_to_num(sl.g(no_arbitrage_grid), nan=-1.0, posinf=0.0, neginf=-1.0)
            # a small margin keeps the solution strictly inside the constraint, not on its edge
            r = np.append(r, penalty * np.minimum(g - 1e-3, 0.0) / np.sqrt(len(g)))
        return r

    best = None
    for i in range(starts):
        x0 = [w.min() * rng.uniform(0.2, 1.0), rng.uniform(0.02, 0.5), rng.uniform(-0.9, 0.0),
              rng.uniform(k.min() / 2, k.max() / 2), rng.uniform(0.02, 0.3)]
        x0 = np.clip(x0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
        sol = least_squares(resid, x0, bounds=(lo, hi), xtol=1e-12, ftol=1e-12)
        if best is None or sol.cost < best.cost:
            best = sol
    sl = Slice(*best.x)
    return sl, float(np.sqrt(np.mean((sl.w(k) - w) ** 2)))


def butterfly_violations(sl: Slice, k_grid) -> np.ndarray:
    """Log-moneyness points where the implied density is negative."""
    k_grid = np.asarray(k_grid, dtype=float)
    return k_grid[sl.g(k_grid) < -1e-10]


def calendar_violations(near: Slice, far: Slice, k_grid) -> np.ndarray:
    """Points where the later expiry has less total variance than the earlier one."""
    k_grid = np.asarray(k_grid, dtype=float)
    return k_grid[far.w(k_grid) < near.w(k_grid) - 1e-10]


def params(sl: Slice) -> tuple:
    return astuple(sl)
