# Journal
_Newest first. Short entries as work happens: what was done, what was learned, what surprised us._

## 2026-12-07
- Synced rules to v1.7: STATUS.md now updates in every PR (CI-enforced); the guard hook now tracks branch switches within a command and ignores quoted/heredoc text. Branch names can't contain dots (`chore/sync-rules-v1-7`).
- Started Docker Desktop and the Postgres 16 container; Alembic connects.
- Tested Alpaca feeds: the free plan serves historical SIP daily bars; IEX has nothing for 2016.
- Added the `daily_bars` migration plus schema tests (skip without DATABASE_URL).
- Built the Phase 1 loader (`uv run --env-file .env python -m trading.load_bars`): 35 ETFs, raw + adjusted, 95,526 rows each, ~27 s per full reload.
- Gotcha: Alpaca's `end` is inclusive and daily bars are stamped at midnight New York, so the first run picked up today's unfinished bar. The loader now drops bars dated on or after `end`.
- Gotcha: NaN in nullable columns (trade_count, vwap) must be converted to None before insert, or Postgres rejects it on BIGINT.

## 2026-12-04
- Scaffolded the project with project-format-toolkit v1.5.0.
