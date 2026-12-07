# Decisions
_Newest first. One entry per decision: what was asked, what we chose, why. Never edit old entries. Add a new one that supersedes them._

## 2026-12-07: Sync universal rules to v1.7 (STATUS.md in every PR)
Asked: Update the copied project-format-toolkit rules and hooks from v1.5 to v1.7.
Chose: Take v1.7 as is, and add its new CI step by hand (ci.yml isn't a synced file): PRs fail unless they touch STATUS.md or carry the `skip-status` label. Created the `skip-status` label on GitHub.
Why: STATUS.md had gone stale after PR #1 because it was only rewritten at shutdown. Updating it in each PR keeps main's STATUS current after every merge.

## 2026-12-07: Store raw and adjusted daily bars, from the SIP feed
Asked: Which Alpaca feed, and how should split/dividend adjustments be stored?
Chose:
- Feed: `sip` (consolidated tape) for historical bars. A test call showed the free plan returns historical SIP bars (only the latest 15 minutes are restricted), while IEX returned no bars at all for 2016.
- Table `daily_bars` keyed on (symbol, date, adjustment), storing both `raw` and `all` (split + dividend adjusted) bars. Phase 1 reloads full history on every run.
Why: IEX carries only ~2-3% of US volume and its highs, lows and closes can differ from the official ones, which would distort volume filters and backtests. Adjusted prices change retroactively whenever a new dividend or split occurs, so incremental appends would mix old and new adjustment bases; at ~35 symbols a full reload takes seconds.

## 2026-12-07: Three-phase symbol universe
Asked: Which symbols should we load? Index funds, top stocks by volume, up-and-coming, value and cyclical names, without the whole market.
Chose: Separate the data universe (what we store) from strategy universes (rules computed point-in-time over stored data).
- Phase 1: ~35 ETFs covering broad index, style/factor, the 11 sectors, international, bonds and commodities, since 2016-01-01.
- Phase 2: all listed US stocks; liquidity and momentum universes as point-in-time rules; handle delisted symbols.
- Phase 3: a fundamentals/sector data source, only if value or sector stock-picking proves necessary.
Why: Picking today's top stocks and backtesting them from 2016 is survivorship bias. Universes must be recomputed as of each date from data that includes losers. ETFs give clean proxies for every category (value, sectors, cyclicals) with no survivorship problem, and are enough to build the loader and backtest workflow first. Alpaca has no fundamentals or sector labels, hence Phase 3.

## 2026-12-04: Mixed project type and two PR templates
Asked: Which project type, and which PR template?
Chose:
- Type: mixed (pipeline + analysis + reporting app later), scaffolded as `pipeline`, since the Alpaca data load is what everything else depends on.
- PR templates: both. C Data is the default (`.github/pull_request_template.md`), and B Standard is available at `.github/PULL_REQUEST_TEMPLATE/standard.md`. Each PR uses the one that fits.
Why: Some modules move data on a schedule, some produce analysis, and a reporting view may come later. Many PRs won't touch data, so forcing the data sections on every PR adds noise.

## 2026-12-04: Project setup choices
Asked: How should this project be set up? (/project-format-toolkit:project-starter interview)
Chose:
- Type: pipeline
- Data storage: PostgreSQL 16 via Docker Compose + Alembic migrations (default)
- PR template: C Data
- Deploy: none
- GitHub Issues: off (default)
Why: Postgres gives the Alpaca loader, backtests and a later reporting app one shared, versioned store; running by hand is enough until a nightly load is needed.
