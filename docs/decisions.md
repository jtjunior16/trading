# Decisions
_Newest first. One entry per decision: what was asked, what we chose, why. Never edit old entries. Add a new one that supersedes them._

## 2026-12-07: Delisting returns from deal terms, then Wikipedia's reason, never a blanket -30%
Asked: What return should the engine book when a held S&P 500 member's bars end?
Chose: `trading.delistings.load_delistings`, in order:
1. A config override (`sp500.delist_returns`).
2. 0% when the bars stop only because of the 63-session tail cap (the stock kept trading).
3. Alpaca corporate actions, stored in a new `corporate_actions` table (`python -m trading.load_corporate_actions`): cash per share / last close - 1; for stock deals, acquirer shares x acquirer close on the effective date (+ cash) / last close - 1; name change 0%; worthless removal -100%. Results outside [-50%, +100%] are treated as bad data.
4. Wikipedia's removal reason: receivership or bankruptcy -100%; acquisitions, mergers, renames and spin-offs 0%.
5. The engine's -30% default.
Why: Of the 93 members whose listing really ended since 2016, 91 were acquisitions or renames and two were bank failures (SIVB, FRC). Where Alpaca has deal terms (36 cases, from 2020 on) the computed returns are -3% to +7%, mean about +1%, so 0% is a sound fallback for earlier acquisitions; -30% would have charged a false loss on each. Alpaca's corporate actions start in late 2019 and have no worthless removals for these members, so Wikipedia's reason covers 2016-2019 and the failures.

## 2026-12-07: Repair Alpaca's broken spin-off adjustments with a zero-return day
Asked: Alpaca's adjusted series inverts spin-off adjustments (fake -70% to -85% ex-date returns on RTX, TGNA, APTV, SW ...). How to fix it?
Chose: `trading.stock_bars.repair_spinoffs`, applied to every fetched series (ETFs, members, predecessor tickers) before stitching. It flags a day when the adjusted/raw close ratio changes by more than 5% and the adjusted return is further from zero than the raw return, then scales the earlier adjusted prices so that day's adjusted return is zero. The loader prints each repaired day.
Why: A correct split, dividend or spin-off adjustment always pulls the return towards zero relative to raw; only a broken one pushes it away, so the rule doesn't touch correct adjustments. The true return on a spin-off day is the parent plus the spun-off shares, about the market's move, so zero is close; computing it exactly needs spin-off ratios and the new company's price, which Alpaca's corporate actions don't cover before 2020. Rejected: computing our own adjustments from raw prices plus corporate actions (same data gap).

## 2026-12-07: One price history per S&P 500 company: stitch old tickers, bound by runs
Asked: Alpaca serves bars by ticker as of each date, so renamed companies have their early history under an old ticker and delisted companies' tickers get reused by other securities (APC, CAM, NFX, FB). How should member bars be loaded?
Chose:
- Store each member's bars under its membership symbol. Fill history before a ticker change from the old ticker (`sp500.predecessor_tickers` in config.yaml, plus every `ticker_renames` entry inverted). The switch is the start of the member's latest unbroken run of bars, or an explicit date in config when the new ticker carried another security without a gap (CTRA was Contura Energy until 2021).
- Adjusted prices of a stitched segment are scaled so the seam day's return is zero. Raw prices stay as traded.
- Keep only runs of bars (split at gaps over 20 sessions) that overlap a membership period, and at most 63 sessions after a member's last removal.
- Fetch predecessor tickers one per request. Each batch is replaced in one transaction (delete, then insert), so rows dropped by these rules don't linger.
Why: Bounding bars exactly at the removal date would make the engine treat every company that left the index but kept trading as delisted, at -30%. Runs with a tail cap keep real exit prices for monthly and quarterly rebalances while dropping later ticker reuse. A rename often coincides with a merger ratio or spin-off (Praxair to Linde at 1.45 shares) that the two tickers' adjustment factors don't reconcile, so a computed seam could invent a 20% move; a zero-return seam costs one day of real return. Alpaca drops an old ticker's bars when its successor is in the same request (DLPH with APTV). Not stitched: Paramount (Alpaca's PARA history before 2025 is another, penny-priced security).

## 2026-12-07: S&P 500 membership storage, renames in config, certifi for HTTPS
Asked: How to store the rebuilt membership, handle tickers renamed while in the index, and fetch Wikipedia reliably?
Chose:
- Two tables, fully replaced on each load: `sp500_changes` (the parsed changes table, for auditing) and `sp500_membership` (periods [start_date, end_date), NULL start = before the first recorded change, NULL end = current member).
- Renames as a hand-maintained map in `config.yaml` (`sp500.ticker_renames`), applied to added tickers. The loader lists unmatched additions/removals as anomalies to review.
- Fetch over HTTPS with certifi's CA bundle, with verification on.
Why: Wikipedia history gets corrected, so a full replace keeps the tables in step with the source. Wikipedia doesn't record renames as index changes (FB was added in 2013 but is META today), and there is no free rename feed before ~2019, so a short reviewed list is the reliable option; with 16 entries there are no anomalies since 2016. Python's default SSL context on Windows also loads the OS certificate store, where an expired root broke Wikipedia's chain; certifi's current bundle verifies it correctly.

## 2026-12-07: Own vectorized backtest engine, with delisting returns
Asked: Use a backtesting library (backtrader, vectorbt, ...) or write our own?
Chose: A small own engine (`src/trading/backtest.py`): daily, long-only, close-to-close, strategies supply target weights. Built for the stock universe from day one: one-day execution lag in the engine, a point-in-time `tradable` mask, delisting exits, gaps carried at the last price. Defaults: 5 bps per trade, 0% on cash, delisting return -30% unless a symbol-specific one is given (cash merger premium, -1.0 for worthless removals).
Why: At daily frequency a backtest is weights x next-day returns minus costs, about 150 lines we can fully test, versus a library's own data model and hidden behavior. The lag lives in the engine so no strategy can introduce lookahead. -30% is a common conservative assumption for performance-related delistings when the actual outcome is unknown, which matters for 2016-2019 where Alpaca's corporate-actions data is thin.

## 2026-12-07: Phase 2 universe from S&P 500 membership history (Wikipedia)
Asked: Alpaca has bars for delisted stocks but no reliable list of them. Where does the point-in-time stock universe come from?
Chose: Option B: S&P 500 membership by date, rebuilt from Wikipedia ("List of S&P 500 companies" for current members with GICS sector and CIK; "Historical components of the S&P 500" for dated additions/removals). Prices from Alpaca; Alpaca corporate actions for merger terms. Rejected for now: A (Alpaca only: misses many 2016-2019 delistings and bankruptcies) and C (paid security master, ~$30-50+/month), which stays the route for small/up-and-coming stocks later.
Why: Free, largely survivorship-free for large caps, and the delisted names (SIVB, FRC, SBNY, TWTR, ATVI, CELG, XLNX) are all in the changes table. Validation: rebuilt membership must stay near 500 names on every date since 2016.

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
