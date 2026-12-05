# trading
Load stock market data from the Alpaca Trading API, backtest strategies, and track a portfolio.

@.claude/universal-rules.md
@STATUS.md

## Project specifics (these override defaults in universal-rules.md)
- Type: mixed: pipeline (Alpaca data load) + analysis (backtests, portfolio tracking) + a reporting app later. Scaffolded as `pipeline`.
- Deploy: none
- Data storage: PostgreSQL 16 via Docker Compose + Alembic migrations (default)
- PR template: two templates. `.github/pull_request_template.md` (C Data) is the default. `.github/PULL_REQUEST_TEMPLATE/standard.md` (B Standard) and `data.md` (C Data) are the alternatives. Use Data when a PR touches tables, schemas, migrations or backfills, and Standard otherwise. When opening a PR with `gh pr create`, pass `--body-file` with the matching template filled in.
- GitHub Issues: off (default)

<!-- Add project rules and overrides below. Record the reason for each one in docs/decisions.md. -->
