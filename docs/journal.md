# Journal
_Newest first. Short entries as work happens: what was done, what was learned, what surprised us._

## 2026-12-07
- First baseline run (`python -m trading.run_baselines`), 2017-02-01 to 2026-12-04, 5 bps per trade: SPY buy-and-hold CAGR 14.3% (vol 18.0%, max DD -33.8%, Sharpe 0.83); 60/40 SPY/IEF 9.2% (10.7%, -21.2%, 0.87); SPY 200-day trend into SHY 7.9% (12.9%, -29.2%, 0.65, 4.1x turnover a year); sector momentum top 3 of 11, 12-1 months, 12.2% (18.6%, -31.2%, 0.71, 5.2x). Over this mostly rising decade nothing beats holding SPY on return; 60/40 has the best Sharpe. The trend filter halved the 2020 drawdown (-16% vs SPY's -34%) but whipsawed through 2022 into 2023, where its own worst drawdown (-29%) bottomed on 2023-03-13.
- Gotcha: YAML 1.1 reads a bare `off:` key as the boolean False, so the trend parameter is named `fallback`. A config test checks every parameter name is a string.
- Loaded Alpaca corporate actions for the 745 member and predecessor tickers: 312 rows (103 cash mergers, 98 stock, 30 stock-and-cash, 81 name changes, no worthless removals); the earliest is 2019-12-09. Gotcha: `CorporateActionsRequest`'s default `limit=1000` caps the total, not a page.
- Delisting returns (`python -m trading.delistings`): 218 members' bars end early. 125 are the tail cap (0%); of the 93 real ends, 36 come from deal terms (mean +1%), 1 name change, 56 from Wikipedia reasons (54 acquisitions/renames at 0%, SIVB and FRC at -100%), 2 config overrides (BRCM, PCP: no reason on Wikipedia). None fall back to -30%.
- Equal-weight S&P 500 (monthly, tradable mask) 2016-2026: CAGR 12.4% with a blanket -30% on delistings vs 12.9% with these returns (89 exits). SPY returned 4.27x over the same span vs 3.76x for equal weight.
- Fixed: `run_backtest(delist_returns=...)` raised on a pandas Series (`series or {}`), though its signature accepts one. Found while wiring delisting returns into a test run.
- Loaded daily bars for the 727 S&P 500 members since 2016 (`python -m trading.load_bars`, ~6 min with the ETFs): 1,705,488 rows per adjustment for 760 symbols. 725 members have bars. STI (SunTrust) and TE (TECO) have none: Alpaca's bars for those tickers belong to later securities and are dropped. Member price coverage is at least 98.6% on every trading day (mean 99.7%).
- Missing history Alpaca doesn't have: Paramount before 2025-08 (SKYD), TechnipFMC before 2017 (FTI), old Alcoa before 2016-10 (AA), old Sandisk in 2016 (SNDK), QuintilesIMS in 2017 (Q). Most delisted names miss 2-5 days before their removal date, which is normal (trading stops before S&P's effective date).
- Alpaca serves tickers point-in-time: CTRA's bars start in 2018 as Contura Energy, COG holds Cabot's history, LB/FOXA/PX were reused after their companies renamed. Nine tickers (APC, CAM, NFX, CSRA, PCL, POM, SPLS, BBBY, ANSS) came back years later as other securities. These drove the stitch-and-bound rules (see decisions.md).
- Alpaca quirk: requesting DLPH together with APTV returns no DLPH bars; alone it returns 2016-2020. Predecessor tickers are now fetched one per request.
- Repaired Alpaca's inverted spin-off adjustments: 17 days across the fetched series, including RTX, TGNA, APTV/DLPH, SW, AIV, EQT (Equitrans), ARNC, CNX, AA, MAC, plus over-adjusted special dividends (RKT, SPGI). After the repair, the only adjusted daily moves over 50% on membership days are real events (SIVB, FRC, the March 2020 oil names, PCG, GL, MRNA).
- Found: Alpaca's adjusted ("all") series inverts spin-off adjustments. Before the ex-date it multiplies prices by about 2-5x instead of reducing them, so the ex-date shows a fake -70% to -85% return (RTX 2020-04-03, TGNA 2017-06-01, APTV 2017-12-05, SW 2016-05-16; AIV 2020-11-03 the other way). Every other day's return is unaffected.
- Reused tickers with no gap (old Alcoa to new Alcoa as AA on 2016-11-01, UA class A to class C in April 2016) can't be detected from bars; the tail cap limits the damage after removals.
- Rebuilt S&P 500 membership from Wikipedia (`python -m trading.load_sp500`): 503 current members, 416 changes, 888 periods, 727 tickers members at some point since 2016. Members per business day since 2016: 503-507; the 506-507 days are spin-offs (Fox, Carrier/Otis, Vontier, Organon, Constellation) that S&P holds alongside the parent for a day or more.
- 30 anomalies on the first pass, nearly all renames (FB->META, PCLN->BKNG, CDAY->DAY ...). After 16 rename entries in config.yaml, 13 remain, all before 2016. Also fixed: Cboe's ticker uses a `{{BZX link|...}}` template, and one 2013 row had stray `|` characters.
- Gotcha: urllib on Windows failed Wikipedia with "certificate has expired" while curl worked. Cause: Python's default context loads the Windows store with an expired root. Fixed by verifying with certifi's bundle.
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
