# Status
_Last saved: 2026-12-07 · Updated in every PR (universal-rules §4); /project-format-toolkit:save-state rewrites it at shutdown if it changed since the last PR._

## Where things stand
Phase 1 data is loaded and the backtest engine is in place.
- Data: `daily_bars` holds raw and adjusted daily bars for 35 ETFs, 2016-01-04 to 2026-12-04, from Alpaca's SIP feed. Loader: `uv run --env-file .env python -m trading.load_bars` (full reload, ~27 s).
- Backtest engine: `trading.backtest.run_backtest(prices, weights, tradable=, delist_returns=, cost_bps=5)` plus `trading.data.load_prices` and `trading.metrics.summarize`. One-day execution lag, point-in-time tradable mask, delisting exits (-30% default), gaps carried. Checked: SPY buy-and-hold through the engine equals SPY's adjusted price ratio exactly; 5,000 symbols x 2,750 days runs in under a second.
- Phase 2 source decided: S&P 500 membership history from Wikipedia + Alpaca bars and corporate actions (`docs/decisions.md`, 2026-12-07). The delisted-data findings are in `docs/journal.md`.
- Postgres runs in Docker (`docker compose up -d` / `down`). Docker Desktop must be running first.

## Roadmap (agreed order; keep surfacing it)
1. ✓ Delisted-data check: Alpaca has bars for delisted stocks but no reliable list. Chose S&P 500 membership from Wikipedia.
2. ✓ Backtest engine (this PR).
3. ▶ Phase 2 data load: parse the Wikipedia pages into dated membership (a `sp500_membership` table, so a `data:` PR), check it stays near 500 names on every date since 2016, load bars for every ticker that was a member since 2016, bound each ticker's history by its dates (reused tickers like FB), and collect merger terms from Alpaca corporate actions for delisting returns.
4. Baseline strategies + runner: SPY buy-and-hold, 60/40, SPY 200-day trend, sector momentum; then stock-level versions on the S&P 500 universe.

## Open questions
- How to handle tickers that changed (FB → META) when matching Wikipedia's historical tickers to Alpaca symbols: Alpaca corporate-actions name changes only cover ~2019 onward.
- Optional: schedule the loader daily (Windows Task Scheduler), and cap Docker/WSL2 resources with `%UserProfile%\.wslconfig`.
