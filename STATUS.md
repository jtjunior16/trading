# Status
_Last saved: 2026-12-07 · Updated in every PR (universal-rules §4); /project-format-toolkit:save-state rewrites it at shutdown if it changed since the last PR._

## Where things stand
Phase 1 data is loaded: daily bars for 35 ETFs since 2016, from Alpaca's SIP feed, in local Postgres.
- `daily_bars` table (#2): keyed on (symbol, date, adjustment), with both `raw` and `all` (split + dividend adjusted) bars. 95,526 rows per adjustment, 2016-01-04 to 2026-12-04. XLC starts 2018-06-19 (its launch).
- Loader (#3): `uv run --env-file .env python -m trading.load_bars`. Reloads full history every run (~27 s) and upserts. Only completed sessions are loaded (the range ends yesterday, New York time).
- Universe and feed live in `config.yaml` (`alpaca.feed: sip`, `alpaca.start_date`, `universe:` groups).
- The three-phase universe plan and the SIP/adjustment choices are in `docs/decisions.md` (2026-12-07).
- Rules synced to project-format-toolkit v1.7: every PR now updates STATUS.md, and CI enforces it (the `skip-status` label opts a PR out).
- Postgres runs in Docker (`docker compose up -d` / `down`). Docker Desktop must be running first.

## Next steps
1. A basic backtest framework on `daily_bars` (adjusted prices): e.g. SPY buy-and-hold vs. a moving-average crossover or sector rotation.
2. Optional: schedule the loader daily (Windows Task Scheduler), or keep running it by hand.
3. Phase 2: all listed US stocks, point-in-time liquidity/momentum universes, and delisted symbols.

## Open questions
- Phase 2: can Alpaca supply bars for delisted tickers, and where do we get the list of them (survivorship bias)?
- Optional: cap Docker/WSL2 resources with `%UserProfile%\.wslconfig` (e.g. memory=2GB, processors=2).
