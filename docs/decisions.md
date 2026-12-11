# Decisions
_Newest first. One entry per decision: what was asked, what we chose, why. Never edit old entries. Add a new one that supersedes them._

## 2026-12-10: Dashboard design: six pages, fixed colour roles, hover definitions everywhere
Asked: How should the model-comparison dashboard look and behave?
Chose:
- Streamlit + Plotly, local only (`uv run streamlit run app/dashboard.py`). Pages: Leaderboard, Model detail, Compare (2-4 runs), Features, Integrity, Glossary. Page code lives in `trading.dashboard` (one module per page with `render()`); `app/dashboard.py` only wires navigation.
- Colour by role, the same everywhere: model / first run blue, momentum orange, SPY grey reference; compared runs take the categorical slots in fixed order (blue, orange, aqua, yellow; at most 4). Signed values (IC, correlation) use a diverging blue/red scale with a grey zero. Palette: the data-viz skill's validated reference values, with its dark steps when Streamlit is in dark mode.
- Every table header and metric title shows its glossary definition on hover; feature rows carry their definition; every chart has hover values and a collapsed data table under it, so no number is hover-only.
- Validation trials, reproduction checks and the test-set run are separate views of the leaderboard, never mixed in one table; SPY and momentum appear as reference rows over the same dates.
Why: Fixed colour roles let the eye carry meaning between pages; validation and test numbers cover different dates and mean different things. The palette validator script couldn't run here (no Node.js), so the palette's documented, pre-validated slots are used unchanged.

## 2026-12-10: Model-comparison dashboard: local Streamlit app on an experiment store, with a glossary
Asked: How should models and validation results be compared visually, with definitions of terms like IC and Sharpe on hand?
Chose:
- A local Streamlit app (next PR) with five views: leaderboard, model detail, compare, features, integrity. It reads the run folders directly, so new runs appear on refresh. Nothing is published.
- An experiment store first: `report()` now saves daily return curves (model, SPY, top-50 momentum); `python -m trading.modeling.rebuild` recreated them for the 23 earlier runs from their saved predictions (no refit; each checked against its saved CAGR and Sharpe); `trading.modeling.experiments` turns run folders into tidy tables and computes the trial count and luck hurdle.
- One source of definitions, `trading.glossary`: every metric, method term and abbreviation (short definition used as hover text, how to read it, formula, source module), plus an entry for every configured feature built from the feature's own description. A test fails if any leaderboard column or feature lacks one.
Why: The user wants to compare runs and understand every term without looking it up elsewhere. Keeping definitions in one module means hover text and the Glossary page can't drift apart, and new features are covered automatically. Rebuilding curves from saved predictions avoids refitting (which would count as new trials).

## 2026-12-10: Verdict: fundamentals give no clear improvement at the 4-week horizon
Asked: Did the fundamental features improve the models, by the rule fixed before the runs?
Chose: No clear improvement. The ensemble with fundamentals beat the price-only ensemble on IC t (1.76 vs 1.74) and Sharpe (0.76 vs 0.73), but its deflated Sharpe at 20 trials is 0.49, below the 0.55 bar. The fundamental features and code stay (they cost nothing to keep and help the MLP and LightGBM slightly); the price-only ensemble remains the reference result.
Why: The pre-registered rule needs all three conditions. The gains are within noise after seven more trials, the fundamentals-only composite was negative out of sample, and the ensemble trailed in 2023-2024. A 4-week target mostly rewards reversal, which fundamentals don't capture; testing a longer horizon is the natural next step.

## 2026-12-10: Pre-registered test of whether fundamentals help (validation only)
Asked: How do we judge whether the fundamental features improve the models, now that the test set is spent?
Chose (fixed before any run):
- Judged on the 2019-2024 walk-forward folds only. Every run counts as a trial for the deflated Sharpe (13 before this). Price-only results (#13-#19) stay as the comparison; new runs get new names.
- Runs, 7 trials: composite_fund (all 47 stock features, selected inside each fold), composite_fundonly (fundamental features only), ols_fund, lgbm_fund, lgbm_fund_sector (sector as a categorical feature), mlp_fund, ensemble_fund (rank mean of composite_fund, ols_fund, the better of the two LightGBM runs by validation IC, mlp_fund).
- Verdict: fundamentals help only if ensemble_fund beats the price-only ensemble (IC +0.0236, t 1.74, Sharpe 0.73) on both the IC t-stat and Sharpe, and its deflated Sharpe at the new trial count is at least 0.55 (the price-only ensemble's). Otherwise: no clear improvement, whatever single models show.
- `--features price` is the price-only set: price and market features without sector-neutral versions (which need the SEC sector label). It reproduces the earlier composite and OLS results exactly (checked, not counted as trials).
Why: With the test set gone, the main protection against fooling ourselves is fixing the comparison and the bar before looking. Requiring both IC and Sharpe to improve, and the deflated Sharpe not to fall, guards against a lucky single metric after more trials.

## 2026-12-10: Fundamental features: usable the day after filing, TTM from derived quarters, FF12 sectors
Asked: How should the EDGAR values become weekly, point-in-time features?
Chose:
- A value is usable on a signal date only if it was filed at least one day before (filed < date). Values whose period ended more than 15 months earlier are missing.
- Flows are trailing-12-month sums of the last four consecutive quarters. Quarters come from 3-month values where filed, otherwise from year-to-date differences (Q2 = 6M - Q1, Q3 = 9M - 6M, Q4 = annual - 9M), otherwise Q4 = annual - (Q1 + Q2 + Q3). A derived quarter is known when its later filing is. The latest annual value is used when it ends later (annual-only filers).
- Balance-sheet items take the value with the latest period end filed so far, plus the value about a year earlier for growth.
- Market cap = filed share count x raw close. Share counts are scaled for splits after their date, detected from the raw/adjusted price ratio (changes inside 0.7-1.45 are treated as dividend drift and ignored).
- Features: log market cap; value (book-to-market with positive equity, earnings yield, sales/price, cash-flow yield); quality (ROE, ROA, cash flow/assets, accruals, gross profit/assets, operating margin, leverage); growth (asset growth, sales growth, net share issuance, quarterly earnings change / assets).
- Sector = Fama-French 12 industries from SIC (Ken French's definitions), a dataset label rather than a feature. First Republic and Signature Bank are set to Money in config. `neutral: sector` z-scores a feature within each industry each week (groups under 5 stocks are missing); sector-neutral versions of book-to-market, earnings yield, cash-flow yield, cash flow/assets and 4-week reversal are configured.
Why: Using a filing from its date onward (not its period end) is what keeps fundamentals point in time; most companies report cash flow only year to date, so quarters have to be derived. Split-adjusting share counts keeps market cap continuous through splits (checked on Apple 2020 and Nvidia 2024). FF12 is a standard, published mapping that covers delisted members, which Wikipedia's GICS sectors don't.

## 2026-12-10: Fundamentals from SEC EDGAR, first-reported values keyed by CIK
Asked: Where should fundamental data come from, and how is it kept point in time?
Chose:
- Source: SEC EDGAR XBRL company facts (free, official, covers delisted filers). Not yfinance (latest values only), not a paid vendor for now (Sharadar is the fallback if EDGAR proves too messy).
- Key: the SEC's CIK (Central Index Key), which never changes or gets reused, unlike tickers. `company_ciks` maps every member since 2016: Wikipedia's CIK for current members (503), a normalised-name match restricted to companies that filed 10-K/10-Qs while the symbol was a member (188), and 34 checked overrides in config.yaml `edgar.cik_overrides`. First Republic and Signature Bank filed with the FDIC, so they have no SEC data (null).
- `fundamentals` keeps one row per (CIK, item, period): the first value filed in an original 10-Q/10-K/10-KT, with its filing date. Amendments and later restated values are ignored, so a backtest sees only what was public then.
- Items: revenue, gross profit, operating income, net income, operating cash flow, assets, liabilities, equity, shares outstanding. Each has a priority list of XBRL fields, combined across years, since fields change (revenue moved to RevenueFromContractWithCustomer... in 2018). Share counts reported per class in one filing are summed.
- The SEC contact goes in `SEC_USER_AGENT` in .env (quoted), never in code or config. Raw responses are cached gzip-compressed in data/raw/edgar/ (gitignored).
- Sector: the SEC's SIC code per company (stored in company_ciks), which covers removed members where Wikipedia's GICS sector doesn't.
Why: The spike showed EDGAR covers the delisted names (SVB, Twitter, Celgene ...), has filing dates for every value, and first filings arrive 20-60 days after period end. Keying by CIK avoids the ticker-reuse traps found in the price data. Storing only first-reported values makes the table point in time by construction.

## 2026-12-10: Final ensemble, chosen on validation before the test set is run
Asked: Which ensemble goes to the one-time test-set run, and how is it chosen?
Chose (fixed before running the test set):
- Members: the best model of each family on validation: composite, OLS, LightGBM, MLP.
- Methods: mean of weekly ranks, or stacking (non-negative weights per year fitted only on earlier years' out-of-sample predictions). Rule: stacking only if it beats the mean by more than 0.005 IC and has a higher Sharpe.
- Validation (2019-2024): mean IC +0.024 (t 1.74), Sharpe 0.73; stacked IC +0.017 (t 1.24), Sharpe 0.68. The rule picks the mean.
- The test run (`python -m trading.modeling.final_test`) refits each member on all train-split rows (2016 to late 2024), predicts 2025-01-03 to 2026-10-30, blends with equal weights, and backtests through 2026-12-04. It refuses to run again once `data/processed/experiments/_test_run/result.json` exists. Judged as a single trial (no deflation).
Why: Members and method are picked from validation only, by a rule written down before the test result exists, so the test score can't have been tuned to. The members' weekly ranks correlate only 0.13-0.47, which is why averaging them helps. Equal weights are hard to overfit; the year-by-year stacked weights swung widely (LightGBM 0.00-0.25, composite 0.15-0.48), a sign of noise.

## 2026-12-10: MLP with one fixed regularised setting, averaged over 3 seeds
Asked: How should the neural network be built ("start simple with scikit-learn")?
Chose: scikit-learn `MLPRegressor` on all features (standardised by training mean and std, missing as 0), hidden layers (32, 16), L2 alpha 0.01, Adam, batch 1,024, up to 50 epochs with early stopping on a random 10% of training rows; predictions averaged over seeds 0, 1, 2. No inner tuning. PyTorch not added.
Why: Inner tuning was noisy for the linear and tree models, and each MLP fit takes ~20 s, so a single sensible setting is cheaper and less prone to fitting noise. Seed averaging removes most of a single network's run-to-run variance. The early-stopping holdout overlaps neighbouring rows' targets, so it can stop late, but it never touches the validation fold. Result (2019-2024): the best single model so far, IC +0.023 (t 1.45), Sharpe 0.76, 16.8% CAGR (equal to SPY's return; SPY's Sharpe 0.90). Not yet significant: the deflated Sharpe after 11 trials is 0.59.

## 2026-12-10: Tree models with conservative fixed settings and two-candidate grids; SHAP from LightGBM itself
Asked: How should the random forest and LightGBM be set up and explained?
Chose:
- Both use every feature, market-wide ones included, so they can switch stock signals on and off by regime.
- Conservative settings for a noisy target: forest of 300 trees, 20% row samples, 33% of features per split; LightGBM with 300 rounds at 0.03, 1,000-row minimum leaves, 50% row and column subsampling, L2 10. `TunedModel` chooses between only two candidates (forest depth 4 / leaf 2,000 or depth 8 / leaf 500; LightGBM 7 or 31 leaves), because inner tuning was noisy for the linear models.
- Importance: permutation (IC lost when a feature is shuffled across stocks within each week, on the last fold), the model's own (impurity or gain), and mean |SHAP| from LightGBM's built-in tree SHAP. The `shap` package is not added.
Why: Small grids limit how much noise tuning can fit. Within-week shuffling keeps each feature's weekly distribution, which is what the models see. LightGBM's own SHAP is exact for trees and avoids a heavy dependency. Result (2019-2024): LightGBM IC +0.015 (t 1.03), positive in 5 of 6 years, Sharpe 0.63; forest IC +0.003, Sharpe 0.58; SPY 0.90.

## 2026-12-10: Linear models on stock features, tuned by inner walk-forward IC; no statsmodels
Asked: How should OLS, Ridge, Lasso and Elastic Net be fitted and tuned?
Chose:
- Inputs are the stock features with missing values as 0. Market-wide features enter only as products with each stock feature (`:interactions`), since on their own they shift every stock's score equally in a week.
- `TunedModel` (trading.modeling.tuning) picks the penalty by inner walk-forward splits on the last 2 years of each fold's training rows, purged by horizon + 1 weeks, scored by mean weekly IC; then refits on all the fold's training rows. Reused by the tree and MLP models.
- scikit-learn added; statsmodels not. OLS standard errors assume independent rows, which overlapping weekly targets on a panel are not; the harness's Newey-West IC t-stat is the honest test.
Why: Same harness and inputs for every model keeps comparisons fair. Result (2019-2024): OLS best (IC +0.013, t 1.21; Sharpe 0.74 vs SPY 0.90, daily excess Sharpe +0.01). Tuned Ridge, Lasso and Elastic Net did worse because 2-year inner validation is too noisy: the chosen penalty jumped between extremes from fold to fold. That's a finding to carry into the tree models (prefer small, fixed grids and strong defaults).

## 2026-12-10: Feature selection happens inside each fold; the composite is the benchmark model
Asked: How should "take the variables that perform well, check they aren't correlated, then combine them" work without biasing the validation scores?
Chose:
- `python -m trading.modeling.screen` reports, on train rows only: weekly rank IC per stock feature (mean, Newey-West t, hit rate, by year), decay against 1-, 4- and 12-week forward returns, the pooled within-week rank correlation between features, greedy clusters at |rho| >= 0.7 (strongest feature leads), and the leaders' VIF.
- `CompositeModel` repeats that selection inside every fold on the fold's training rows: keep features with |t| >= 2, keep each cluster's leader, sign by training IC, predict the equal-weighted mean of the signed z-scores. It is the benchmark the fitted models must beat.
- Market-wide features have no cross-sectional IC, so the screen and the composite skip them; the tree models get them.
- The checkpoint ("no stable IC means rethink features") is judged passed but weak: short-term reversal is consistent (negative IC in 7-9 of 9 years for 1-week and 4-week returns), and the composite has monotone deciles out of sample, but its IC t-stat is 1.1 and the portfolio trails SPY. Continue to the fitted models, which can use interactions and market features.
Why: Choosing features by their 2019-2024 IC and then scoring on 2019-2024 would make any selection look good. Equal weights are hard to overfit, so they are the honest baseline for regression, trees and the MLP. Clustering first avoids counting one signal several times (4-week momentum and the 10-week MA gap are the same bet).

## 2026-12-10: Model scoring: yearly walk-forward folds, purge by target end, staggered books
Asked: How should every model be cross-validated and scored, without touching the 2025-26 test set?
Chose:
- One fold per validation year, 2019-2024; train on all earlier train-split rows (expanding window; rolling N years is an option). Gap and test rows are never used.
- Purge rather than a fixed embargo: a training row is dropped when its target ends on or after the first validation date (about 4 weeks with 4-week targets). `embargo_weeks` can add more. Dates are never split across train and validation.
- Tuning (later PRs) uses inner walk-forward splits on the last 2 years of each fold's training rows.
- Scores: weekly rank IC (mean, Newey-West t-stat with 3 lags, hit rate, by year), decile returns, and a top-50 equal-weight portfolio through the engine (5 bps, delisting returns) next to SPY and top-50 12-1 momentum, on prices cut at 2024-12-31.
- The portfolio holds 4 staggered weekly books, each held 4 weeks (each week's top 50 replaces the book from 4 weeks earlier).
- A block-bootstrap interval for Sharpe (21-day blocks, 2000 samples) and the deflated Sharpe ratio, with trials counted from the runs saved in data/processed/experiments/.
- Every model shares a `fit(X, y)` / `predict(X)` interface; missing feature values are filled with 0 (the weekly mean of a z-scored feature).
Why: Yearly folds give six independent out-of-sample years, each long enough to score. Purging by each row's own target end removes exactly the overlapping labels, however the horizon changes. Weekly ICs of overlapping 4-week targets are autocorrelated, so a plain t-stat would overstate significance. Staggered books use every week's signal and remove the luck of which week is the rebalance week. Cutting prices before the test start makes it impossible for this harness to report a test-period number. The deflated Sharpe guards against picking the luckiest of many variants.

## 2026-12-10: Modeling setup: weekly stock panel, 4-week ranked target, sealed 2025-26 test set
Asked: How should the modeling phase (regressions, transforms and lags, random forest, NN, an ensemble, correlation-based feature selection) be set up?
Chose:
- The models predict which S&P 500 members will do best over the next 4 weeks compared with the other members (cross-sectional), not the market's direction. Stocks only; no ETF market-timing model for now.
- Weekly data: one row per member per week, dated the week's last trading day (normally Friday). Features use data up to that day.
- Target: the forward return from the day after the signal to the day after the week 4 weeks later (exactly what the engine earns when trading the signal next day and rebalancing every 4 weeks), with gaps carried and delisting returns applied as in the engine. Ranked across that week's members (-0.5 to 0.5).
- Stock features are winsorised (1%/99%) and z-scored across each week's members; market-wide features (SPY trend and vol, TLT/GLD returns, IEF-SHY, breadth) are left as they are.
- Features are registry functions configured in config.yaml `modeling.features` with list parameters expanding into variants and transforms (log, sqrt, log1p, diff_k, lag_k, mean_k, pct_k) applied in order.
- Train and validation: 2016-2024, scored by walk-forward cross-validation (built in the next PR). Test: 2025-01-01 on, sealed, run once with the final ensemble. Rows dated before 2025 whose target reaches into 2025 are labelled `gap` and left out of training.
- The dataset is a Parquet file (data/processed/features/, gitignored) rebuilt by `python -m trading.modeling.dataset`, not a database table.
- NN: scikit-learn's MLP first; PyTorch only if it earns a place later.
- Roadmap, one PR each: panel and features; walk-forward CV and evaluation; feature screen and correlations (checkpoint); linear models; random forest and LightGBM; MLP; ensemble and the test-set run.
Why: About 700 stocks x 500 weeks gives the models ~280k rows; one market series gives ~500, too few for trees or NNs. Ranking removes the market's level, so a model learns stock selection and a week in 2020 is comparable with one in 2017. Matching the target to the engine's execution means a model scored on the target is scored on what the portfolio would earn. The test set is sealed because after comparing many variants on validation years, the winner partly fits those years by luck; untouched years give an unbiased check. Parquet keeps the dataset fast to rebuild and change without migrations.

## 2026-12-07: Stock-level baselines pick from point-in-time S&P 500 members
Asked: How should stock-level baselines (equal weight, top-N momentum) choose stocks on the S&P 500 universe?
Chose:
- A baseline with `universe: sp500` in config.yaml gets every member since `start_date` as `symbols`, and `membership_mask` as `tradable`. A stock is eligible on a signal date only if it is a member that day and has a price that day (`trading.strategies.eligible`). The engine also gets the mask and the delisting returns from `load_delistings`.
- Equal weight splits the book across all eligible members at each month end. Momentum ranks eligible members by 12-1 month return and holds the top 50 at 2% each.
- Momentum may use a stock's price history from before it joined the index (the loaded bars include the run leading into membership).
Why: Choosing from today's members would be survivorship bias, the main trap for stock-level backtests. Filtering in the strategy (not only in the engine) keeps weights summing to 1 rather than leaving the slots of excluded stocks in cash. The equal-weight result tracks RSP within 0.3 points of CAGR a year, which checks the membership, bars, stitching and delisting returns together. Top 50 at month end is the common academic setup and keeps the portfolio diversified; other N can be added in config.

## 2026-12-07: Baseline strategies as config-driven weight functions, compared from a common start
Asked: How should the baseline strategies (SPY buy-and-hold, 60/40, SPY 200-day trend, sector momentum) be built and compared?
Chose:
- Each strategy is a plain function in `trading.strategies` from a price table to target weights; `trading.run_baselines` runs every entry in config.yaml `backtest.baselines` through the engine.
- Signals are checked at month end (60/40 rebalance, trend check, momentum rebalance). Trend holds SPY above its 200-day average, otherwise SHY. Sector momentum holds the top 3 of the 11 sector ETFs by 12-month return skipping the latest month (12-1), 1/3 each.
- Metrics start on the first day every strategy holds a position (after the longest warm-up), so all rows cover the same period.
- Equity curves and the summary go to `data/processed/backtests/` as Parquet, gitignored: they are regenerated by each run.
Why: Functions plus config make adding a strategy a two-line change and keep strategies testable without a database. Month-end checks are the common convention for these baselines and keep turnover and costs realistic. Comparing from different start dates would credit strategies with no warm-up for extra years.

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
