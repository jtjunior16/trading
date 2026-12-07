# Status
_Last saved: 2026-12-07 · Updated in every PR (universal-rules §4); /project-format-toolkit:save-state rewrites it at shutdown if it changed since the last PR._

## Where things stand
Phase 1 data, the backtest engine, S&P 500 membership (Phase 2A) and member daily bars (Phase 2B) are in place.
- Bars (#7): `daily_bars` holds raw and adjusted daily bars, 2016-01-04 to 2026-12-04, from Alpaca's SIP feed, for 35 ETFs and 725 of the 727 S&P 500 members since 2016 (1.7M rows per adjustment). Loader: `uv run --env-file .env python -m trading.load_bars` (full reload, ~6 min; needs `sp500_membership` loaded first). Member bars are stitched to predecessor tickers (`sp500.predecessor_tickers` + `ticker_renames`) and bounded to runs overlapping membership plus 63 sessions (`trading.stock_bars`). Member price coverage >= 98.6% every day.
- Backtest engine (#5): `trading.backtest.run_backtest(prices, weights, tradable=, delist_returns=, cost_bps=5)`, `trading.data.load_prices`, `trading.metrics.summarize`. One-day execution lag, point-in-time tradable mask, delisting exits (-30% default), gaps carried.
- S&P 500 membership (#6): `uv run --env-file .env python -m trading.load_sp500` rebuilds it from Wikipedia into `sp500_changes` and `sp500_membership` (periods [start, end)). 727 tickers were members at some point since 2016; 503-507 members on every business day; no anomalies since 2016. `trading.sp500.membership_mask(periods, dates)` gives the engine's `tradable` table. Renames live in `config.yaml` under `sp500.ticker_renames`.
- Postgres runs in Docker (`docker compose up -d` / `down`). Docker Desktop must be running first.

## Roadmap (agreed order; keep surfacing it)
1. ✓ Delisted-data check: Alpaca has bars for delisted stocks but no reliable list. Chose S&P 500 membership from Wikipedia.
2. ✓ Backtest engine (#5).
3. ▶ Phase 2 data load:
   - ✓ A. S&P 500 membership history from Wikipedia (#6).
   - ✓ B. Daily bars for the member tickers (#7).
   - ▶ B2. Fix Alpaca's inverted spin-off adjustments in the adjusted series (fake -70% to -85% days on RTX, TGNA, APTV, SW, AIV ...): detect ex-dates where the adjusted/raw ratio jumps and the adjusted return is further from zero than the raw one, and rescale so that day's return is zero.
   - C. `corporate_actions` table from Alpaca (mergers, name changes, worthless removals) and a function that turns it into the engine's `delist_returns`.
4. Baseline strategies + runner: SPY buy-and-hold, 60/40, SPY 200-day trend, sector momentum; then stock-level versions on the S&P 500 universe.

## Open questions
- Known data gaps (Alpaca has no bars): Paramount before 2025-08, TechnipFMC before 2017, old Alcoa Jan-Oct 2016, Sandisk 2016, QuintilesIMS 2017, SunTrust, TECO. Acceptable for now; revisit if a strategy is sensitive to them.
- Optional: schedule the loaders (Windows Task Scheduler), and cap Docker/WSL2 resources with `%UserProfile%\.wslconfig`.
