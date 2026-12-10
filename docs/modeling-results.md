# Modeling results: can price-based models pick S&P 500 winners?

_Written 2026-12-10, after the one-time test-set run. Roadmap PRs #13–#19; decisions in [decisions.md](decisions.md)._

## Short answer

There is a faint, real signal, and it held up on unseen data. It isn't strong enough yet to trade on.

- The final ensemble ranked stocks about as well on the sealed 2025–26 test set as it did on validation: an IC of +0.023, against +0.024 on validation.
- Its portfolio beat SPY's return over the test period (14.4% vs 12.3% a year) but not its risk-adjusted return (Sharpe 0.69 vs 0.74).
- Plain 12-1 momentum did better than both (20.6%, Sharpe 0.76).
- None of the results is statistically significant. The portfolio also trades about 20 times a year, so costs and timing matter a lot.

## What was tested

- **Question:** each Friday, which S&P 500 members will beat the other members over the next 4 weeks? The universe is point-in-time membership, with delisting returns included.
- **Inputs:** 31 features built from daily prices and volume:
  - momentum, reversal, volatility, drawdown, moving averages
  - dollar volume, illiquidity, beta and correlation to SPY
  - six market-wide regime features: SPY trend and volatility, bond and gold returns, a rate-curve proxy, and breadth
  - no fundamentals.
- **Target:** the 4-week forward return, ranked across the members that week. It's measured exactly as the backtest engine would earn it: buy the day after the signal, sell the day after week 4.
- **Validation:** walk-forward. Each year from 2019 to 2024 is predicted by a model trained only on earlier years. Training rows whose targets overlap the validation year are dropped.
- **Test:** 2025-01 to 2026-12, sealed until the end and run once, by a rule fixed in advance.
- **Portfolio:** the top 50 by prediction, equal weight, held as 4 staggered weekly books. Costs are 5 bps per trade, and results are compared with SPY and a top-50 momentum strategy.

## Validation results (2019–2024)

The IC is the weekly rank correlation between predictions and outcomes. "t" is its Newey-West t-stat, where about 2 would be significant. The spread is the top decile's 4-week return minus the bottom decile's. Excess Sharpe is the Sharpe of the daily return over SPY.

| Model | IC | t | Years IC > 0 | Spread | CAGR | Sharpe | Max DD | Turnover | Excess Sharpe |
|---|---|---|---|---|---|---|---|---|---|
| 12-1 momentum (one feature) | +0.003 | 0.16 | 4/6 | −0.17% | 13.8% | 0.67 | −36.8% | 8.8x | −0.15 |
| Composite (reversal basket) | +0.015 | 1.07 | 4/6 | +0.46% | 14.4% | 0.63 | −50.3% | 23.6x | −0.03 |
| OLS | +0.013 | 1.21 | 3/6 | +0.30% | 15.9% | 0.74 | −38.1% | 19.2x | +0.01 |
| Ridge / Lasso / Elastic Net (tuned) | +0.001 to +0.003 | 0.1–0.3 | 2–3/6 | ≤ 0 | 11.5–12.6% | 0.57–0.61 | about −41% | about 19.5x | −0.28 to −0.40 |
| Ridge with market interactions | −0.002 | −0.12 | 3/6 | −0.13% | 10.0% | 0.49 | −42.4% | 18.3x | −0.28 |
| Random forest | +0.003 | 0.17 | 2/6 | −0.18% | 11.8% | 0.58 | −40.4% | 20.1x | −0.32 |
| LightGBM | +0.015 | 1.03 | 5/6 | +0.32% | 14.1% | 0.63 | −42.7% | 19.4x | −0.06 |
| MLP (3 seeds) | +0.023 | 1.45 | 4/6 | +0.49% | 16.8% | 0.76 | −41.2% | 18.3x | +0.07 |
| **Ensemble, rank mean** | **+0.024** | **1.74** | **5/6** | +0.46% | 16.2% | 0.73 | −42.7% | 21.5x | +0.04 |
| Ensemble, stacked | +0.017 | 1.24 | 3/6 | +0.34% | 15.1% | 0.68 | −43.6% | 21.4x | −0.01 |
| SPY | | | | | 16.8% | 0.90 | −33.8% | | |
| Top-50 momentum baseline | | | | | 14.8% | 0.71 | −35.9% | 7.6x | |

## Test-set result (2025-01-06 to 2026-12-04, run once)

The ensemble is the equal-weight rank average of composite, OLS, LightGBM and MLP, each refit on 2016–2024.

| | CAGR | Volatility | Sharpe | Max DD | Turnover |
|---|---|---|---|---|---|
| Ensemble | 14.4% | 23.6% | 0.69 | −20.7% | 20.6x |
| SPY | 12.3% | 17.7% | 0.74 | −18.8% | |
| Top-50 momentum | 20.6% | 30.9% | 0.76 | −28.0% | 6.6x |

- **Ranking quality:**
  - The ensemble's IC was +0.023 (t 0.85 over 96 weeks): +0.041 in 2025 and +0.002 in 2026.
  - By member: MLP +0.028, OLS +0.024, LightGBM +0.019, composite −0.000.
  - The top-decile minus bottom-decile spread was +0.58% per 4 weeks.
- **Against SPY:** the excess-return Sharpe was +0.23, but its 95% interval runs from −0.89 to +1.19.

## What we learned

1. **The signal held up out of sample, so it's real.** The test IC matches validation, and every fitted member was positive on the test set. Validation scores were not an artefact of overfitting.
2. **It's also small.** An IC of about 0.02 is normal for price-only stock selection. Two years of test data can't separate it from luck (t 0.85), and six validation years only get to t 1.74.
3. **Most of it is short-term reversal.** Stocks that rose most over the last 1–4 weeks tend to lag over the next 4. That's the one feature family consistent year to year. Turnover is the cost: about 20x a year, against 7x for momentum.
4. **Combining models helped more than any single model.** The members' rankings correlate only 0.13–0.47, and the rank average had the best validation t (1.74).
5. **Tuning inside folds didn't pay.** With two years of inner validation, the chosen Ridge penalty and tree sizes jumped between extremes from fold to fold. Fixed, conservative settings (OLS, MLP) did better.
6. **The models didn't make better use of regime features.** LightGBM split mostly on market-wide features, but neither it nor linear interactions beat simpler models.
7. **Momentum is regime-dependent.** It lost in 2021 and won strongly in 2022, 2024 and the test period. Over these windows it was the strongest single strategy on return.

## Where to go next

The test set is now spent, so any new variant has to be judged on validation, with the deflated Sharpe counting every attempt.

- **Cut turnover before adding complexity.** Hold longer, trade only when a stock's rank changes enough, or blend the ensemble with momentum, whose returns differ from reversal's. Turnover is where most of the gap to SPY goes.
- **Add information the models don't have:** fundamentals (value, quality, earnings revisions) and full sector history (for sector-neutral signals). Price data on its own looks close to exhausted.
- **Paper-trade the ensemble on Alpaca** alongside SPY and momentum. That gives a live, cost-inclusive check without real money.

## Reproduce

```
uv run --env-file .env python -m trading.modeling.dataset
uv run python -m trading.modeling.screen
uv run --env-file .env python -m trading.modeling.run --model <composite|ols|ridge|lasso|enet|rf|lgbm|mlp>
uv run --env-file .env python -m trading.modeling.ensemble --method mean
```

The test-set run (`python -m trading.modeling.final_test`) refuses to run again while `data/processed/experiments/_test_run/` holds its result.
