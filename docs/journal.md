# Journal
_Newest first. Short entries as work happens: what was done, what was learned, what surprised us._

## 2026-12-07
- Delisted-data check (read-only API calls): Alpaca serves bars for delisted tickers back to 2016 (SIVB, FRC, BBBY, TWTR, ATVI, CELG, XLNX, WORK) but its inactive-asset list misses most of them (19,133 inactive, 85% OTC). Corporate actions list mergers with deal terms (TWTR cash merger at 54.20 vs last close 53.70) but are near-empty before 2020; worthless removals only from 2023.
- Ticker trap: META returns Facebook's history back to 2016, while FB returns Meta until 2022-06-08 and then a different security that reused the ticker. Ticker histories need start/end bounds.
- Wikipedia S&P 500 pages parse fine via `action=raw`: 502 current members (with GICS sector, CIK), 417 dated changes (251 since 2016).
- Built the backtest engine. SPY buy-and-hold through the engine equals SPY's adjusted price ratio exactly (4.2585x, CAGR 14.2%, max drawdown -33.8% in 2020). 5,000 symbols x 2,750 days runs in 0.7 s.
- Synced rules to v1.7: STATUS.md now updates in every PR (CI-enforced); the guard hook now tracks branch switches within a command and ignores quoted/heredoc text. Branch names can't contain dots (`chore/sync-rules-v1-7`).
- Started Docker Desktop and the Postgres 16 container; Alembic connects.
- Tested Alpaca feeds: the free plan serves historical SIP daily bars; IEX has nothing for 2016.
- Added the `daily_bars` migration plus schema tests (skip without DATABASE_URL).
- Built the Phase 1 loader (`uv run --env-file .env python -m trading.load_bars`): 35 ETFs, raw + adjusted, 95,526 rows each, ~27 s per full reload.
- Gotcha: Alpaca's `end` is inclusive and daily bars are stamped at midnight New York, so the first run picked up today's unfinished bar. The loader now drops bars dated on or after `end`.
- Gotcha: NaN in nullable columns (trade_count, vwap) must be converted to None before insert, or Postgres rejects it on BIGINT.

## 2026-12-04
- Scaffolded the project with project-format-toolkit v1.5.0.
