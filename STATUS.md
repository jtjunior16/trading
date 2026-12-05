# Status
_Last saved: 2026-12-04 · Overwritten by /project-format-toolkit:save-state at the end of each session._

## Where things stand
Project scaffolded with project-format-toolkit v1.5.0 and pushed to the public repo jtjunior16/trading.
- Python 3.13 venv in `.venv`. Dependencies: pandas, pyarrow, pyyaml, sqlalchemy, psycopg, alembic. Dev dependencies: pytest, ruff, pre-commit.
- Alembic is initialised in `migrations/` and reads `DATABASE_URL` from the environment. There are no migrations yet.
- Postgres 16 is defined in `docker-compose.yml` but **not started yet** (skipped during setup).
- There are two PR templates: Data (the default) and Standard (`.github/PULL_REQUEST_TEMPLATE/standard.md`).
- Nothing Alpaca-specific is written yet. The key names are in `.env.example`.

## Next steps
1. Fill in `.env`: POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_DB, DATABASE_URL, and later ALPACA_API_KEY and ALPACA_SECRET_KEY (paper keys).
2. Start the database: `docker compose up -d`, then `uv run --env-file .env alembic upgrade head`.
3. First real task: an Alpaca market-data loader (daily bars → Postgres).

## Open questions
- Which Alpaca data feed/plan (IEX free vs SIP)? Which symbols and history depth?
