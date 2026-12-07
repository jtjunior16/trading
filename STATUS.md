# Status
_Last saved: 2026-12-07 · Updated in every PR (universal-rules §4); /project-format-toolkit:save-state rewrites it at shutdown if it changed since the last PR._

## Where things stand
Phase 1 data and the backtest engine are in place; the S&P 500 membership history (Phase 2, part A) is loaded.
- ETF data: `daily_bars` holds raw and adjusted daily bars for 35 ETFs, 2016-01-04 to 2026-12-04, from Alpaca's SIP feed. Loader: `uv run --env-file .env python -m trading.load_bars` (full reload, ~27 s).
- Backtest engine (#5): `trading.backtest.run_backtest(prices, weights, tradable=, delist_returns=, cost_bps=5)`, `trading.data.load_prices`, `trading.metrics.summarize`. One-day execution lag, point-in-time tradable mask, delisting exits (-30% default), gaps carried.
- S&P 500 membership (#6): `uv run --env-file .env python -m trading.load_sp500` rebuilds it from Wikipedia into `sp500_changes` and `sp500_membership` (periods [start, end)). 727 tickers were members at some point since 2016; 503-507 members on every business day; no anomalies since 2016. `trading.sp500.membership_mask(periods, dates)` gives the engine's `tradable` table. Renames live in `config.yaml` under `sp500.ticker_renames`.
- Postgres runs in Docker (`docker compose up -d` / `down`). Docker Desktop must be running first.

## Roadmap (agreed order; keep surfacing it)
1. ✓ Delisted-data check: Alpaca has bars for delisted stocks but no reliable list. Chose S&P 500 membership from Wikipedia.
2. ✓ Backtest engine (#5).
3. ▶ Phase 2 data load:
   - ✓ A. S&P 500 membership history from Wikipedia (#6).
   - ▶ B. Daily bars for the 727 member tickers since 2016 (about 2M rows per adjustment), each bounded to the period it belonged to that company (reused tickers like FB); report missing tickers and per-day price coverage.
   - C. `corporate_actions` table from Alpaca (mergers, name changes, worthless removals) and a function that turns it into the engine's `delist_returns`.
4. Baseline strategies + runner: SPY buy-and-hold, 60/40, SPY 200-day trend, sector momentum; then stock-level versions on the S&P 500 universe.

## Open questions
- PR B: how reliably do Wikipedia's tickers for removed members match Alpaca symbols (dots like BRK.B, renames after removal)? The load will report misses.
- Optional: schedule the loaders (Windows Task Scheduler), and cap Docker/WSL2 resources with `%UserProfile%\.wslconfig`.
