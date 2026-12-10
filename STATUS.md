# Status
_Last saved: 2026-12-10 · Updated in every PR (universal-rules §4); /project-format-toolkit:save-state rewrites it at shutdown if it changed since the last PR._

## Where things stand
The backtest roadmap is done (#5-#12) and the modeling phase has started: steps 1-2 are in: the weekly feature dataset (#13) and the walk-forward scoring harness (#14). Next: step 3, the feature screen and correlations.
- Bars (#7): `daily_bars` holds raw and adjusted daily bars, 2016-01-04 to 2026-12-04, from Alpaca's SIP feed, for 35 ETFs and 725 of the 727 S&P 500 members since 2016 (1.7M rows per adjustment). Loader: `uv run --env-file .env python -m trading.load_bars` (full reload, ~6 min; needs `sp500_membership` loaded first). Member bars are stitched to predecessor tickers (`sp500.predecessor_tickers` + `ticker_renames`) and bounded to runs overlapping membership plus 63 sessions (`trading.stock_bars`). Member price coverage >= 98.6% every day. Alpaca's broken spin-off adjustments are repaired at load (`repair_spinoffs`: that day's adjusted return set to zero).
- Backtest engine (#5): `trading.backtest.run_backtest(prices, weights, tradable=, delist_returns=, cost_bps=5)`, `trading.data.load_prices`, `trading.metrics.summarize`. One-day execution lag, point-in-time tradable mask, delisting exits (-30% default; `delist_returns` as a dict or Series, #9), gaps carried.
- S&P 500 membership (#6): `uv run --env-file .env python -m trading.load_sp500` rebuilds it from Wikipedia into `sp500_changes` and `sp500_membership` (periods [start, end)). 727 tickers were members at some point since 2016; 503-507 members on every business day; no anomalies since 2016. `trading.sp500.membership_mask(periods, dates)` gives the engine's `tradable` table. Renames live in `config.yaml` under `sp500.ticker_renames`.
- Delisting returns (#10): `trading.delistings.load_delistings(conn)` -> table (symbol, last_date, delist_return, source, detail); `delist_return_series(table)` feeds `run_backtest(delist_returns=...)`. Sources: config override, still trading after the tail cap (0%), Alpaca deal terms from `corporate_actions` (`uv run --env-file .env python -m trading.load_corporate_actions`, coverage from late 2019), Wikipedia removal reason (acquired 0%, receivership -100%), else -30%. Report: `python -m trading.delistings`.
- Baselines (#11): `uv run --env-file .env python -m trading.run_baselines` runs config.yaml `backtest.baselines` (strategy functions in `trading.strategies`: `buy_and_hold`, `fixed_mix`, `trend`, `top_momentum`) and prints CAGR, volatility, max drawdown, Sharpe, Calmar and turnover from a common start; curves saved to `data/processed/backtests/` (gitignored). 2017-02 to 2026-12: SPY 14.3% CAGR / Sharpe 0.83, 60/40 9.2% / 0.87, SPY 200-day trend 7.9% / 0.65, sector momentum 12.2% / 0.71.
- Stock baselines (#12): a baseline with `universe: sp500` picks only from members on each signal date (`trading.strategies.eligible`) and gets delisting returns. Equal-weight S&P 500 12.0% / 0.70 (tracks RSP's 11.7%), top-50 12-1 momentum 14.0% / 0.66 at 7.6x turnover.
- Modeling dataset (#13): `uv run --env-file .env python -m trading.modeling.dataset` (~30 s) writes `data/processed/features/dataset.parquet` + `dataset_manifest.json` (gitignored): one row per S&P 500 member per week (dated the week's last trading day), 284k rows, 31 features, `target` = 4-week forward return (engine-aligned, delisting returns applied) ranked across the week, `split` = train / gap / test (test from 2025-01-01, sealed). Features are registry functions in `trading.modeling.features`, configured in config.yaml `modeling.features` (list params expand; transforms like log, sqrt, mean_4, diff_4). Stock features are winsorised and z-scored across each week's members; market features are not.
- Model scoring (#14): `uv run --env-file .env python -m trading.modeling.run --model feature:mom_12_1` (`feature:<name>:-1` flips the sign) cross-validates over yearly folds 2019-2024 (`trading.modeling.cv`: expanding window, purge by target end, train-split rows only) and prints weekly rank IC (Newey-West t, by year), decile returns, and a top-50 staggered-book backtest vs SPY and top-50 momentum on prices cut at 2024-12-31, with a bootstrap Sharpe interval and the deflated Sharpe. Runs saved to `data/processed/experiments/<name>/` (gitignored); their count is the trial count. Models implement `fit`/`predict` (`trading.modeling.models`). 12-1 momentum: 13.8% / Sharpe 0.67 vs SPY 16.8% / 0.90 (2019-2024).
- Full refresh order: `load_sp500` -> `load_bars` -> `load_corporate_actions` -> `trading.modeling.dataset`.
- Postgres runs in Docker (`docker compose up -d` / `down`). Docker Desktop must be running first.

## Roadmap (agreed order; keep surfacing it)
Backtest roadmap, done: ✓ 1. delisted-data check · ✓ 2. engine (#5) · ✓ 3. Phase 2 data: membership (#6), bars (#7), spin-off repair (#8), delisting returns (#10) · ✓ 4. baselines: ETF (#11), stock-level (#12).

Modeling roadmap (agreed 2026-12-10; weekly, 4-week ranked target, S&P 500 stocks, 2016-2024 train/validation, 2025-26 sealed test):
1. ✓ Weekly panel, features, transforms, target, dataset build (#13).
2. ✓ Walk-forward CV (expanding window, 4-week purge/embargo, dates kept whole, nested tuning) and evaluation (IC, IC by year, decile spread, top-50 backtest vs SPY and momentum; bootstrap and deflated Sharpe) (#14).
3. ▶ Feature screen (IC, decay, stability) and feature-feature correlation clustering; equal-weighted composite as the benchmark model. Checkpoint: no stable IC means rethink features first.
4. Linear models: OLS, Ridge, Lasso, Elastic Net (adds scikit-learn, statsmodels).
5. Random forest and LightGBM, with permutation importance and SHAP.
6. MLP (scikit-learn).
7. Ensemble, then the one-time test-set run and a write-up.
Unplaced: sector history for removed members (Wikipedia has sectors only for current members), for sector-relative features; likely between 3 and 4.

## Open questions
- Portfolio tracking (positions from Alpaca's paper account) is deferred until after the modeling roadmap.
- First look at training rows: weekly rank ICs are small (strongest: short-term reversal, about -0.025). Normal for stock returns; step 3 tests whether any are stable.
- Add RSP to the ETF list so the equal-weight check is part of every run (needs a bar reload).
- Known data gaps (Alpaca has no bars): Paramount before 2025-08, TechnipFMC before 2017, old Alcoa Jan-Oct 2016, Sandisk 2016, QuintilesIMS 2017, SunTrust, TECO. Acceptable for now; revisit if a strategy is sensitive to them.
- Optional: schedule the loaders (Windows Task Scheduler), and cap Docker/WSL2 resources with `%UserProfile%\.wslconfig`.
