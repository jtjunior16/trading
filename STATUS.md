# Status
_Last saved: 2026-12-07 · Updated in every PR (universal-rules §4); /project-format-toolkit:save-state rewrites it at shutdown if it changed since the last PR._

## Where things stand
All four roadmap steps are done: data, engine, and ETF plus stock-level baseline strategies (#11, #12). Next: choose the first strategy to research beyond the baselines (see Open questions).
- Bars (#7): `daily_bars` holds raw and adjusted daily bars, 2016-01-04 to 2026-12-04, from Alpaca's SIP feed, for 35 ETFs and 725 of the 727 S&P 500 members since 2016 (1.7M rows per adjustment). Loader: `uv run --env-file .env python -m trading.load_bars` (full reload, ~6 min; needs `sp500_membership` loaded first). Member bars are stitched to predecessor tickers (`sp500.predecessor_tickers` + `ticker_renames`) and bounded to runs overlapping membership plus 63 sessions (`trading.stock_bars`). Member price coverage >= 98.6% every day. Alpaca's broken spin-off adjustments are repaired at load (`repair_spinoffs`: that day's adjusted return set to zero).
- Backtest engine (#5): `trading.backtest.run_backtest(prices, weights, tradable=, delist_returns=, cost_bps=5)`, `trading.data.load_prices`, `trading.metrics.summarize`. One-day execution lag, point-in-time tradable mask, delisting exits (-30% default; `delist_returns` as a dict or Series, #9), gaps carried.
- S&P 500 membership (#6): `uv run --env-file .env python -m trading.load_sp500` rebuilds it from Wikipedia into `sp500_changes` and `sp500_membership` (periods [start, end)). 727 tickers were members at some point since 2016; 503-507 members on every business day; no anomalies since 2016. `trading.sp500.membership_mask(periods, dates)` gives the engine's `tradable` table. Renames live in `config.yaml` under `sp500.ticker_renames`.
- Delisting returns (#10): `trading.delistings.load_delistings(conn)` -> table (symbol, last_date, delist_return, source, detail); `delist_return_series(table)` feeds `run_backtest(delist_returns=...)`. Sources: config override, still trading after the tail cap (0%), Alpaca deal terms from `corporate_actions` (`uv run --env-file .env python -m trading.load_corporate_actions`, coverage from late 2019), Wikipedia removal reason (acquired 0%, receivership -100%), else -30%. Report: `python -m trading.delistings`.
- Baselines (#11): `uv run --env-file .env python -m trading.run_baselines` runs config.yaml `backtest.baselines` (strategy functions in `trading.strategies`: `buy_and_hold`, `fixed_mix`, `trend`, `top_momentum`) and prints CAGR, volatility, max drawdown, Sharpe, Calmar and turnover from a common start; curves saved to `data/processed/backtests/` (gitignored). 2017-02 to 2026-12: SPY 14.3% CAGR / Sharpe 0.83, 60/40 9.2% / 0.87, SPY 200-day trend 7.9% / 0.65, sector momentum 12.2% / 0.71.
- Stock baselines (#12): a baseline with `universe: sp500` picks only from members on each signal date (`trading.strategies.eligible`) and gets delisting returns. Equal-weight S&P 500 12.0% / 0.70 (tracks RSP's 11.7%), top-50 12-1 momentum 14.0% / 0.66 at 7.6x turnover.
- Full refresh order: `load_sp500` -> `load_bars` -> `load_corporate_actions`.
- Postgres runs in Docker (`docker compose up -d` / `down`). Docker Desktop must be running first.

## Roadmap (agreed order; keep surfacing it)
1. ✓ Delisted-data check: Alpaca has bars for delisted stocks but no reliable list. Chose S&P 500 membership from Wikipedia.
2. ✓ Backtest engine (#5).
3. ✓ Phase 2 data load:
   - ✓ A. S&P 500 membership history from Wikipedia (#6).
   - ✓ B. Daily bars for the member tickers (#7).
   - ✓ B2. Repair of Alpaca's inverted spin-off adjustments (#8): 17 days fixed, each listed by the loader.
   - ✓ C. `corporate_actions` table and delisting returns (#10).
4. ✓ Baseline strategies + runner:
   - ✓ A. ETF baselines and runner (#11): SPY buy-and-hold, 60/40, SPY 200-day trend, sector momentum.
   - ✓ B. Stock-level baselines on the S&P 500 universe (#12): equal weight and top-50 12-1 momentum, point-in-time membership, delisting returns.

## Open questions
- What next after the baselines? Options: research a strategy (e.g. momentum variants: N, volatility scaling, a trend filter), add out-of-sample and statistical checks (walk-forward, bootstrap Sharpe), or start portfolio tracking (positions from Alpaca's paper account).
- Add RSP to the ETF list so the equal-weight check is part of every run (needs a bar reload).
- Known data gaps (Alpaca has no bars): Paramount before 2025-08, TechnipFMC before 2017, old Alcoa Jan-Oct 2016, Sandisk 2016, QuintilesIMS 2017, SunTrust, TECO. Acceptable for now; revisit if a strategy is sensitive to them.
- Optional: schedule the loaders (Windows Task Scheduler), and cap Docker/WSL2 resources with `%UserProfile%\.wslconfig`.
