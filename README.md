# trading

Load stock market data from the Alpaca Trading API, backtest strategies, and track a portfolio.

## What it looks like

![Compare view of the model dashboard](docs/images/compare.png)

*The dashboard's Compare view: three models' 2019–2024 validation results side by side. Left, the growth of $1 in each model's top-50 portfolio against SPY. Right, cumulative weekly IC (how well each model ranked stocks, added up week by week).*

The project picks stocks from the S&P 500 as it stood on each date (point in time, delisted members included), using price and SEC-filing features. Models are scored by walk-forward validation and compared in a local dashboard:

```bash
uv run streamlit run app/dashboard.py
```

Its pages are Leaderboard, Model detail, Compare, Features, Integrity (trial count and the bar a result must clear to beat luck) and Glossary. Hover any column header or metric to see its definition. Findings so far are in [docs/modeling-results.md](docs/modeling-results.md). This is research, not investment advice.

### More views

**Leaderboard:** every scored run, sortable, next to SPY and top-50 momentum over the same dates. The header shows how many runs have been tried and the Sharpe a run would reach by luck after that many tries.

![Leaderboard](docs/images/leaderboard.png)

**Model detail:** one run's metrics, with its growth of $1 against momentum and SPY, and its drawdown (fall from the running peak).

![Model detail](docs/images/model-detail.png)

**Features:** how well each input predicted returns on its own (IC, information coefficient), with a plain-language definition, and IC by year as a heatmap (blue = predicted well, red = backwards).

![Features](docs/images/features.png)

## Setup
```bash
uv sync                                          # creates .venv and installs locked dependencies
uv run pre-commit install --hook-type pre-commit --hook-type commit-msg
uv run --no-project python scripts/sync_env.py   # creates .env from .env.example; then fill in the values
```
```bash
docker compose up -d                       # local Postgres 16
uv run --env-file .env alembic upgrade head
```

## Working with Claude Code
This repo was scaffolded with the **project-format-toolkit** plugin. Say "start session" to begin and "I have to go" to save state. Run `/project-format-toolkit:toolkit` for every command.

- Rules: `.claude/universal-rules.md` (don't edit here; overrides go in `CLAUDE.md`)
- Current status: `STATUS.md` · Decisions: `docs/decisions.md` · Journal: `docs/journal.md`
