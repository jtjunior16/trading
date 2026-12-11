"""Plain-language definitions of every metric, abbreviation and feature shown to the user.

One source for the dashboard's hover text and its Glossary page, and for
reports. Each term has:
- label: how it's shown (column header, tile title),
- short: one or two sentences, used as the hover text,
- read: how to read it in this project (what's good, typical ranges),
- formula: how it's computed, where there is one,
- source: the module that computes it.

`feature_terms` builds an entry for every configured feature from the feature
function's own description, so new features are covered automatically.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Term:
    label: str
    short: str
    read: str = ""
    formula: str = ""
    source: str = ""
    group: str = "metric"  # metric, run, method, data, feature


TERMS: dict[str, Term] = {
    # ------------------------------------------------------------ run fields
    "run": Term(
        "Run",
        "The saved name of one model run (a folder under data/processed/experiments/).",
        group="run",
    ),
    "kind": Term(
        "Kind",
        "trial = a scored model run that counts toward the deflated Sharpe; check = a "
        "reproduction check of an earlier run (not counted); test = the one-time run on the "
        "sealed 2025-26 test set.",
        group="run",
    ),
    "family": Term(
        "Family",
        "The type of model: single feature, composite, linear (OLS, Ridge, Lasso, Elastic Net), "
        "trees (random forest, LightGBM), neural net (MLP) or ensemble.",
        group="run",
    ),
    "model": Term(
        "Model spec",
        "The model as passed to `python -m trading.modeling.run --model`, e.g. `ols`, "
        "`composite:t=1`, `ensemble:mean`.",
        group="run",
    ),
    "feature_set": Term(
        "Features",
        "Which inputs the model saw: price (price, volume and market-wide features), "
        "fundamental (SEC-filing features only) or all.",
        group="run",
    ),
    "sector": Term(
        "Sector input",
        "Whether the model was given each stock's industry (Fama-French 12, from its SEC SIC "
        "code) as an input. LightGBM only.",
        group="run",
    ),
    "trials_at_run": Term(
        "Trials at run",
        "How many trials had been run, this one included, when this run was scored. The "
        "deflated Sharpe used this number.",
        group="run",
    ),
    "start": Term("Start", "First trading day of the scored portfolio.", group="run"),
    "end": Term("End", "Last trading day of the scored portfolio.", group="run"),
    "run_at": Term("Run at", "When the run was scored.", group="run"),
    # --------------------------------------------------------------- metrics
    "ic_mean": Term(
        "IC",
        "Information coefficient: how well the model's ranking of stocks matched their actual "
        "ranking over the next 4 weeks, as a correlation from -1 to +1, averaged over weeks.",
        "0 = no skill. 0.02-0.05 is normal for stock picking and can be worth trading; above "
        "0.05 is unusually strong (check for mistakes); negative means the ranking was backwards.",
        "Each week: Spearman rank correlation between prediction and 4-week forward return "
        "across the S&P 500 members. Then the mean over weeks.",
        "trading.modeling.evaluate.ic_by_date",
    ),
    "ic_t": Term(
        "IC t-stat",
        "How confident we can be that the average IC isn't zero. Uses Newey-West standard errors "
        "because weekly ICs of overlapping 4-week targets are correlated.",
        "About 2 or more is conventionally significant; below 1 is indistinguishable from luck. "
        "After many trials, even 2 can be luck.",
        "mean(IC) / Newey-West standard error with 3 lags.",
        "trading.modeling.evaluate.ic_summary",
    ),
    "ic_hit_rate": Term(
        "Hit rate",
        "Share of weeks with a positive IC: how often the ranking pointed the right way.",
        "50% is a coin flip. With small ICs, 52-58% is typical even for a real signal.",
        "count(weekly IC > 0) / weeks.",
        "trading.modeling.evaluate.ic_summary",
    ),
    "years_positive": Term(
        "Years IC > 0",
        "In how many calendar years the average IC was positive. A rough check of stability.",
        "A signal positive in only some years is regime-dependent.",
        source="trading.modeling.evaluate.ic_summary",
    ),
    "spread": Term(
        "Decile spread",
        "The 4-week return of the top 10% of stocks by prediction minus the bottom 10%, averaged "
        "over weeks: what a long-short version would earn per 4 weeks, before costs.",
        "Positive and rising steadily across deciles is the pattern to look for.",
        "mean over weeks of (mean return of decile 10 - mean return of decile 1).",
        "trading.modeling.evaluate.decile_returns",
    ),
    "cagr": Term(
        "CAGR",
        "Compound annual growth rate: the steady yearly return that would turn the starting "
        "value into the ending value.",
        "Compare with SPY over the same dates. Includes 5 bps trading costs.",
        "(ending value / starting value) ^ (1 / years) - 1.",
        "trading.metrics.cagr",
    ),
    "volatility": Term(
        "Volatility",
        "How much the portfolio's daily returns swing, scaled to a year (annualised standard "
        "deviation).",
        "SPY is about 18-20%. Higher means a bumpier ride.",
        "std(daily returns) x sqrt(252).",
        "trading.metrics.annual_volatility",
    ),
    "sharpe": Term(
        "Sharpe",
        "Return per unit of risk: average daily return divided by its volatility, annualised, "
        "with a 0% risk-free rate.",
        "SPY was about 0.9 in 2019-2024. Above 1 is very good for a long-only stock portfolio. "
        "Compare within the same dates.",
        "mean(daily return) / std(daily return) x sqrt(252).",
        "trading.metrics.sharpe",
    ),
    "sharpe_low": Term(
        "Sharpe low (95%)",
        "Lower end of the 95% range for the true Sharpe, from a block bootstrap of daily returns.",
        "Above 0 means the Sharpe is unlikely to be luck (before counting trials).",
        "2.5th percentile of Sharpe over 2,000 resamples of 21-day blocks.",
        "trading.modeling.stats.bootstrap_sharpe",
    ),
    "sharpe_high": Term(
        "Sharpe high (95%)",
        "Upper end of the 95% range for the true Sharpe, from a block bootstrap.",
        formula="97.5th percentile of Sharpe over 2,000 resamples of 21-day blocks.",
        source="trading.modeling.stats.bootstrap_sharpe",
    ),
    "max_drawdown": Term(
        "Max drawdown",
        "The largest fall from a peak to a later low, as a percentage of the peak.",
        "SPY's was about -34% (March 2020). Closer to 0 is better.",
        "min over time of (value / running peak - 1).",
        "trading.metrics.max_drawdown",
    ),
    "annual_turnover": Term(
        "Turnover",
        "How much of the portfolio is traded in a year, as a multiple of its value. Drives "
        "trading costs.",
        "1x = the whole portfolio replaced once a year. Momentum trades about 7.6x; the "
        "reversal-heavy models about 15-24x.",
        "sum(value traded) / average portfolio value / years.",
        "trading.metrics.summarize",
    ),
    "excess_sharpe": Term(
        "Excess Sharpe vs SPY",
        "Sharpe of the portfolio's daily return minus SPY's daily return: how consistently it "
        "beat SPY, per unit of the difference's volatility.",
        "Above 0 means it beat SPY on average; how far above shows how reliably.",
        "Sharpe(model daily return - SPY daily return).",
        "trading.modeling.stats.bootstrap_sharpe",
    ),
    "dsr": Term(
        "Deflated Sharpe",
        "The probability that the true Sharpe is above zero, after allowing for non-normal "
        "returns and for how many variants were tried (the best of many tries looks good by luck).",
        "0 to 1. Above 0.95 is strong evidence. It falls as trials pile up even if results don't.",
        "Probabilistic Sharpe ratio against the Sharpe expected from the best of N tries with no "
        "skill (Bailey & Lopez de Prado, 2014).",
        "trading.modeling.stats.deflated_sharpe",
    ),
    "hurdle_sharpe": Term(
        "Luck hurdle",
        "The Sharpe that the best of all trials so far would reach by luck alone, with no real "
        "skill. A run needs to clear it to stand out.",
        "Rises with every trial.",
        "Expected maximum Sharpe of N trials with a true Sharpe of 0.",
        "trading.modeling.stats.expected_max_sharpe",
    ),
    "trials": Term(
        "Trials",
        "The number of scored model runs so far. Every variant tried counts, because picking the "
        "best of many is itself a source of luck.",
        group="method",
    ),
    # --------------------------------------------------------------- methods
    "walk_forward": Term(
        "Walk-forward validation",
        "Each year from 2019 to 2024 is predicted by a model trained only on earlier years, then "
        "the window moves forward. The time-series version of cross-validation.",
        group="method",
        source="trading.modeling.cv",
    ),
    "fold": Term(
        "Fold",
        "One step of walk-forward validation: one validation year and the training rows before it.",
        group="method",
    ),
    "purge": Term(
        "Purge",
        "Dropping training rows whose 4-week target overlaps the validation year, so the model "
        "never learns from returns it will be scored on.",
        group="method",
    ),
    "validation": Term(
        "Validation set",
        "2019-2024: the years used to compare models and choose settings, through walk-forward "
        "folds.",
        group="method",
    ),
    "test_set": Term(
        "Test set",
        "2025-01 to 2026-12: sealed during development and used once (2026-12-10) for the final "
        "ensemble. Now spent: new ideas are judged on validation only.",
        group="method",
    ),
    "staggered_books": Term(
        "Staggered books",
        "The portfolio holds 4 weekly books of the top 50 stocks, each kept 4 weeks; each week "
        "the newest replaces the oldest. Uses every week's signal without depending on which "
        "week is the rebalance week.",
        group="method",
        source="trading.modeling.evaluate.prediction_weights",
    ),
    "ensemble": Term(
        "Ensemble",
        "A blend of several models: each week their predictions are ranked across stocks and the "
        "ranks averaged.",
        group="method",
        source="trading.modeling.ensemble",
    ),
    "composite": Term(
        "Composite",
        "The benchmark model: inside each fold, pick features whose training IC t-stat is at "
        "least 2, keep the strongest of each correlated group, and average them with their signs.",
        group="method",
        source="trading.modeling.models.CompositeModel",
    ),
    "target": Term(
        "Target",
        "What the models predict: each stock's return over the next 4 weeks (from the day after "
        "the signal), ranked against the other members that week.",
        group="data",
        source="trading.modeling.targets",
    ),
    # ----------------------------------------------------------------- data
    "ttm": Term(
        "TTM",
        "Trailing twelve months: the sum of the last four reported quarters, e.g. TTM revenue.",
        group="data",
        source="trading.fundamentals",
    ),
    "point_in_time": Term(
        "Point in time",
        "Using only what was known on each date: prices up to that day, and SEC figures only "
        "from the day after they were filed.",
        group="data",
    ),
    "cik": Term(
        "CIK",
        "Central Index Key: the SEC's permanent ID for a company. Unlike tickers, it never "
        "changes or gets reused.",
        group="data",
        source="trading.edgar_ciks",
    ),
    "ff12": Term(
        "Fama-French 12 industries",
        "Twelve broad industries (e.g. business equipment, finance, healthcare) assigned from a "
        "company's SEC SIC code. Used as the sector.",
        group="data",
        source="trading.sectors",
    ),
    "sector_neutral": Term(
        "Sector-neutral (_sn)",
        "A feature ranked within each industry each week rather than across all stocks, so "
        "'cheap' means cheap compared with its peers.",
        group="data",
    ),
    "z_score": Term(
        "Z-score",
        "How many standard deviations a value is from the average that week. Features are "
        "z-scored across the week's members.",
        group="data",
    ),
}

WEEK_PARAMS = {"weeks", "lookback", "skip", "short", "long", "fast", "slow"}


def _defaults(fn) -> dict:
    import inspect

    return {
        k: p.default
        for k, p in inspect.signature(fn).parameters.items()
        if p.default is not inspect.Parameter.empty and k != "chunk"
    }


TRANSFORM_WORDS = {
    "log": "log",
    "sqrt": "square root",
    "log1p": "log(1 + x)",
}


def _transform_note(transforms) -> str:
    notes = []
    for t in transforms:
        if t in TRANSFORM_WORDS:
            notes.append(TRANSFORM_WORDS[t])
        elif "_" in t:
            kind, k = t.split("_", 1)
            word = {
                "mean": f"{k}-week average",
                "diff": f"change over {k} weeks",
                "lag": f"value {k} weeks earlier",
                "pct": f"% change over {k} weeks",
            }
            notes.append(word.get(kind, t))
    return ", then ".join(notes)


def _weeks(n: int) -> str:
    return "1 week" if n == 1 else f"{n} weeks"


def _momentum_text(lookback: int, skip: int) -> str:
    """Plain wording for the momentum feature's settings."""
    if skip == 0:
        return f"Return over the last {_weeks(lookback)} (adjusted for splits and dividends)."
    text = f"Return from {_weeks(lookback)} ago to {_weeks(skip)} ago"
    text += f", skipping the latest {_weeks(skip)}"
    if (lookback, skip) == (52, 4):
        text += ": classic 12-1 month momentum"
    return text + "."


def feature_terms(specs) -> dict[str, Term]:
    """A Term for every configured feature (trading.modeling.features.FeatureSpec list)."""
    from trading.modeling.features import FEATURES

    out = {}
    for spec in specs:
        reg = FEATURES[spec.fn]
        doc = (reg.fn.__doc__ or spec.fn).strip().splitlines()[0]
        params = {**_defaults(reg.fn), **spec.params}
        unused = []
        for k, v in params.items():
            if f"`{k}`" not in doc:
                if k in spec.params:
                    unused.append(f"{k}={v}")
                continue
            if isinstance(v, int) and k in WEEK_PARAMS:
                doc = doc.replace(f"`{k}`-week", f"{v}-week")  # "a 40-week average"
                unit = f"{v} week" if v == 1 else f"{v} weeks"
                doc = doc.replace(f"`{k}` weeks", unit).replace(f"`{k}`", unit)
            doc = doc.replace(f"`{k}`", str(v))
        if spec.fn == "momentum":
            doc = _momentum_text(int(params["lookback"]), int(params.get("skip", 0)))
        parts = [doc]
        if unused:
            parts.append(f"Settings: {', '.join(unused)}.")
        if spec.transforms:
            parts.append(f"Transformed: {_transform_note(spec.transforms)}.")
        if spec.neutral:
            parts.append("Sector-neutral: ranked within its industry each week.")
        source = {
            "price": "price and volume",
            "fundamental": "SEC filings",
            "market": "market-wide (same for every stock)",
        }[reg.group]
        out[spec.name] = Term(
            spec.name,
            " ".join(parts),
            read=(
                "Z-scored across the week's members: 0 = average, +1 = one standard deviation "
                "above."
                if reg.kind == "stock"
                else "One value per week for all stocks."
            ),
            source=f"trading.modeling.features.{spec.fn} ({source})",
            group="feature",
        )
    return out


def define(key: str, extra: dict[str, Term] | None = None) -> Term | None:
    return (extra or {}).get(key) or TERMS.get(key)


def help_text(key: str, extra: dict[str, Term] | None = None) -> str:
    """Hover text: the short definition plus how to read it."""
    t = define(key, extra)
    if t is None:
        return ""
    return f"{t.short}\n\n{t.read}".strip()
