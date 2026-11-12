# Option pricing and volatility surface: results

S&P 500 index options, snapshot of 2026-11-12 17:57 UTC, spot 7,635.07. 5,352 quotes downloaded, 2,163 kept after cleaning, 8 monthly expiries.

## Surface

| expiry | days | forward | rate | quotes | atm vol | skew | rmse (vol pts) | max err (vol pts) | inside bid-ask | neg. density points | rmse, free fit | neg. density points, free fit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-20 | 8 | 7,639.2 | 3.27% | 313 | 13.85% | -1.086 | 0.37 | 1.51 | 24% | 0 | 0.37 | 0 |
| 2026-12-18 | 36 | 7,656.8 | 5.14% | 385 | 13.73% | -0.732 | 0.18 | 0.54 | 18% | 0 | 0.16 | 30 |
| 2027-01-15 | 64 | 7,683.8 | 4.98% | 368 | 13.90% | -0.611 | 0.14 | 0.36 | 17% | 0 | 0.12 | 59 |
| 2027-02-19 | 99 | 7,711.1 | 4.62% | 324 | 14.37% | -0.518 | 0.12 | 0.28 | 18% | 0 | 0.11 | 84 |
| 2027-03-19 | 127 | 7,731.5 | 4.80% | 264 | 14.87% | -0.472 | 0.13 | 0.26 | 16% | 0 | 0.13 | 103 |
| 2027-04-16 | 155 | 7,758.3 | 4.95% | 165 | 15.16% | -0.426 | 0.15 | 0.37 | 16% | 0 | 0.13 | 110 |
| 2027-05-21 | 190 | 7,789.4 | 4.86% | 170 | 15.60% | -0.394 | 0.16 | 0.39 | 16% | 0 | 0.14 | 129 |
| 2027-07-16 | 246 | 7,841.4 | 5.07% | 172 | 15.98% | -0.351 | 0.18 | 0.33 | 12% | 0 | 0.15 | 160 |

Forward and rate are implied from put-call parity, not taken from a rates curve. Skew is the slope of implied vol in log-moneyness at the money. "Inside bid-ask" is the share of quotes whose fitted vol lies between the bid and ask vols. Negative density points are counted on 601 points of log-moneyness between -1.5 and 1.5, far beyond the quoted strikes. The last two columns are the same fit without the no-arbitrage penalty: it matches the quotes slightly better and implies a negative density just outside them. 2 quotes were dropped as outliers against the first-pass fit.

![smiles](smiles.png)

![term](term.png)

Calendar arbitrage between neighbouring expiries, on the log-moneyness range both quote:

| near | far | violations | share_of_grid |
|---|---|---|---|
| 2026-11-20 | 2026-12-18 | 0 | 0.0% |
| 2026-12-18 | 2027-01-15 | 0 | 0.0% |
| 2027-01-15 | 2027-02-19 | 0 | 0.0% |
| 2027-02-19 | 2027-03-19 | 0 | 0.0% |
| 2027-03-19 | 2027-04-16 | 0 | 0.0% |
| 2027-04-16 | 2027-05-21 | 0 | 0.0% |
| 2027-05-21 | 2027-07-16 | 0 | 0.0% |

![density](density.png)

## Pricing methods compared

Three-month contract, strike 7,625, spot 7,635.07, vol 14.87% read from the fitted surface, rate 4.70%, dividend yield 1.04%.

| contract | closed form | tree | monte carlo | mc std error | tree ms | mc ms |
|---|---|---|---|---|---|---|
| European call | 266.512 | 266.539 | 266.275 | 0.131 | 3 | 6 |
| European put | 187.250 | 187.277 | 187.013 | 0.131 | 3 | 6 |
| American put |  | 193.110 | 191.879 | 0.537 | 15 | 469 |
| Down-and-out call, barrier 7325, continuous | 223.587 |  | 223.420 | 0.819 |  | 310 |
| Down-and-out call, barrier 7325, daily |  |  | 234.837 | 0.831 |  | 133 |

Greeks of the call: delta 0.569, gamma 0.000690, vega 14.95 per vol point, theta -1.62 per day, rho 10.20 per rate point.

![convergence](convergence.png)
