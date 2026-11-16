# Options pricer and volatility surface

Three option pricers that check each other, and an implied volatility surface fitted to
live S&P 500 index option quotes and tested for static arbitrage.

Results: [results/report.md](results/report.md)

## What is in it

| Module | What it does |
|---|---|
| `optx/black.py` | Black-Scholes-Merton prices, all five greeks, Black-76, implied vol by root finding |
| `optx/tree.py` | Cox-Ross-Rubinstein binomial tree, European and American exercise |
| `optx/mc.py` | Monte Carlo: antithetic draws and a control variate, knock-out barriers with a Brownian bridge, American options by Longstaff-Schwartz |
| `optx/barrier.py` | Reiner-Rubinstein closed forms for single-barrier options |
| `optx/market.py` | Option chain snapshot, quote cleaning, forward and discount factor from put-call parity |
| `optx/svi.py` | Raw SVI fit per expiry, butterfly and calendar arbitrage checks |
| `optx/surface.py` | The whole surface: outlier removal, arbitrage-free fit, interpolation in maturity |

## Results on the snapshot

S&P 500 options, 12 November 2026, spot 7,635. 5,352 quotes downloaded, 2,163 kept, eight
monthly expiries from 8 to 246 days.

### Surface

Fit error is 0.12 to 0.18 vol points RMSE for seven expiries and 0.37 for the 8-day one.
At-the-money vol rises from 13.7% at one month to 16.0% at eight months. Skew is negative
everywhere and flattens with maturity (-1.09 at 8 days, -0.35 at 246 days), and there's no
calendar arbitrage between any neighbouring expiries.

A plain least-squares fit isn't arbitrage free. It matches every quote and still implies a
negative probability density just beyond the last quoted call strike: 675 bad points on a
601-point grid across seven of eight expiries. With a penalty on negative density the count
drops to 0, and the fit error rises by about 0.02 vol points.

Only 12% to 24% of quotes have the fitted vol inside the bid-ask. Five parameters per expiry
can't match a market quoted to a tenth of a vol point, so this surface is good enough to price
and risk-manage with, but I wouldn't make markets from it.

![smiles](results/smiles.png)

### Pricers

Three-month option, strike 7,625, vol 14.87% from the surface:

| Contract | Closed form | Tree | Monte Carlo | MC std error |
|---|---|---|---|---|
| European call | 266.512 | 266.539 | 266.275 | 0.131 |
| European put | 187.250 | 187.277 | 187.013 | 0.131 |
| American put | | 193.110 | 191.879 | 0.537 |
| Down-and-out call, barrier 7,325, watched continuously | 223.587 | | 223.420 | 0.819 |
| Same, watched once a day | | | 234.837 | 0.831 |

The three methods agree on European options to within Monte Carlo error. Early exercise adds
5.86 to the put (3.1%). Watching a barrier once a day instead of continuously is worth 11.3
(5%); a simulation that only checks the barrier at its time steps prices the wrong contract,
and the Brownian bridge correction fixes that at 63 steps. Longstaff-Schwartz comes in 1.2
below the tree, which is its known low bias (the regression gives an exercise rule slightly
worse than the best one). The control variate cuts the Monte Carlo standard error by about 2.7
times for the same paths.

![convergence](results/convergence.png)

## Tests

27 tests. The ones that matter:

- a textbook value (Hull, example 15.6), put-call parity, greeks against finite differences
- tree converges to Black-Scholes; an American call without dividends equals the European
- Monte Carlo within three standard errors of the closed form, for vanilla and barrier
- knock-in plus knock-out equals the vanilla option
- SVI fit recovers known parameters; the density integrates to one
- the arbitrage check flags the known bad slice from Gatheral and Jacquier (2014)
- a synthetic chain priced from a known smile is cleaned back to that smile
- the fitted market surface has no butterfly or calendar arbitrage

## Run it

```
uv venv && uv pip install -e ".[dev]"
.venv/bin/python -m optx.market     # save the current chain to snapshot/ (market hours give better quotes)
.venv/bin/python -m optx            # fit the surface and write results/
.venv/bin/python -m pytest          # the surface tests skip until there is a snapshot
```

## Limits

- The data is the S&P 500, not the Nifty. NSE does not allow automated downloads of its
  option chain. `market.clean` takes any chain with strike, bid, ask, type and expiry, so
  a chain saved by hand from the NSE site works after renaming columns.
- Quotes are a single Yahoo Finance snapshot, delayed, with no trade sizes. The snapshot
  isn't in the repo (Yahoo's data is for personal use), so a new one gives that day's
  surface, not the one in `results/`. A chain taken on 16 November 2026 passed the same 27
  tests.
- SVI is fitted expiry by expiry and interpolated linearly in total variance. That keeps
  the calendar check valid at the fitted expiries but does not guarantee it in between.
- Barrier and American prices use one flat volatility, not the surface (no local or
  stochastic volatility model).

## References

- Gatheral, J. and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. Quantitative Finance 14(1). https://arxiv.org/abs/1204.0646
- Reiner, E. and Rubinstein, M. (1991). Breaking down the barriers. Risk 4(8).
- Longstaff, F. and Schwartz, E. (2001). Valuing American options by simulation. Review of Financial Studies 14(1).
- Hull, J. Options, Futures, and Other Derivatives.
