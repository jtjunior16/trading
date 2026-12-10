"""Feature screen: which features predict, how they relate, which to keep.

Run: uv run python -m trading.modeling.screen

Uses train rows only (2016-2024; never gap or test rows). For every stock
feature:
- IC: weekly Spearman correlation with the 4-week target; mean, Newey-West t,
  hit rate and mean by year.
- Decay: mean IC against 1-, 4- and 12-week forward returns (the dataset's
  `extra_horizons`). A signal whose IC holds at 12 weeks can be traded slowly
  and cheaply; one that is gone by 4 weeks needs fast turnover.
- Correlation between features: Pearson correlation of within-week ranks,
  pooled over all weeks (close to the average weekly Spearman correlation).
- Clusters: greedy. Take the feature with the largest |t|, put every feature
  correlated with it at |rho| >= threshold in its cluster, repeat with the rest.
  The leader of each cluster is the one to keep.
- VIF of the leaders (from the inverse correlation matrix): above ~5 means a
  leader is still largely explained by the others.

Market-wide features (one value per week) have no cross-sectional IC and are
left out here; tree models can still use them as interactions.

The table printed here is for understanding the features. Models that select
features (e.g. `CompositeModel`) redo this selection inside each fold on that
fold's training rows only, so validation scores stay out of sample.
"""

import json

import numpy as np
import pandas as pd

from trading.modeling.evaluate import newey_west_se

THRESHOLD = 0.7


def stock_features(df: pd.DataFrame, features: list[str]) -> list[str]:
    """Features that vary across stocks within a week (drops market-wide ones)."""
    per_week = df.groupby("date")[features].nunique().max()
    return [f for f in features if per_week[f] > 1]


def ic_table(df: pd.DataFrame, features: list[str], target: str = "target") -> pd.DataFrame:
    """Weekly Spearman IC (dates x features), pairwise complete within each week."""
    out = {}
    for f in features:
        sub = df[["date", f, target]].dropna()
        if sub.empty:
            out[f] = pd.Series(dtype=float)
            continue
        g = sub.groupby("date")
        x = g[f].rank()
        y = g[target].rank()
        x = x - x.groupby(sub["date"]).transform("mean")
        y = y - y.groupby(sub["date"]).transform("mean")
        parts = pd.DataFrame({"xy": x * y, "xx": x * x, "yy": y * y, "date": sub["date"]})
        s = parts.groupby("date")[["xy", "xx", "yy"]].sum()
        out[f] = s["xy"] / np.sqrt(s["xx"] * s["yy"]).replace(0, np.nan)
    return pd.DataFrame(out)


def summarize_ics(ics: pd.DataFrame, horizon: int = 4) -> pd.DataFrame:
    """Per feature: ic_mean, ic_t (Newey-West), hit_rate, weeks, and one column a year."""
    rows = {}
    for f in ics.columns:
        ic = ics[f].dropna()
        if len(ic) < 3:
            rows[f] = {"ic_mean": np.nan, "ic_t": np.nan, "hit_rate": np.nan, "weeks": len(ic)}
            continue
        se = newey_west_se(ic, horizon - 1)
        row = {
            "ic_mean": ic.mean(),
            "ic_t": ic.mean() / se if se > 0 else np.nan,
            "hit_rate": (ic > 0).mean(),
            "weeks": len(ic),
        }
        row.update(ic.groupby(pd.DatetimeIndex(ic.index).year).mean().rename(str).to_dict())
        rows[f] = row
    return pd.DataFrame(rows).T


def decay(df: pd.DataFrame, features: list[str], horizons: dict[str, str]) -> pd.DataFrame:
    """Mean weekly IC of each feature against each forward-return column (label -> column)."""
    return pd.DataFrame(
        {label: ic_table(df, features, col).mean() for label, col in horizons.items()}
    )


def rank_correlation(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Correlation of within-week centred ranks, pooled over weeks (pairwise complete)."""
    ranks = df.groupby("date")[features].rank(pct=True)
    ranks = ranks - ranks.groupby(df["date"]).transform("mean")
    return ranks.corr()


def greedy_clusters(
    strength: pd.Series, corr: pd.DataFrame, threshold: float = THRESHOLD
) -> list[tuple[str, list[str]]]:
    """[(leader, members)], strongest leader first. strength: e.g. |IC t| per feature."""
    remaining = list(strength.dropna().sort_values(ascending=False).index)
    clusters = []
    while remaining:
        leader = remaining.pop(0)
        members = [f for f in remaining if abs(corr.loc[leader, f]) >= threshold]
        remaining = [f for f in remaining if f not in members]
        clusters.append((leader, members))
    return clusters


def vif(corr: pd.DataFrame) -> pd.Series:
    """Variance inflation factor of each feature given the others: diag(inverse correlation)."""
    inv = np.linalg.pinv(corr.fillna(0).to_numpy())
    return pd.Series(np.diag(inv), index=corr.index, name="vif")


def main() -> None:
    from trading.config import ROOT
    from trading.modeling.dataset import feature_columns, load_modeling_config
    from trading.modeling.run import EXPERIMENTS_DIR, load_dataset

    cfg = load_modeling_config()
    df = load_dataset()
    train = df[df["split"] == "train"]
    feats = stock_features(train, feature_columns(train))
    market = [f for f in feature_columns(train) if f not in feats]
    print(
        f"Train rows {len(train):,} ({train.date.min().date()} to {train.date.max().date()}), "
        f"{len(feats)} stock features; market-wide features left out: {market}"
    )
    ics = ic_table(train, feats)
    table = summarize_ics(ics, cfg.horizon)
    horizons = {f"{h}w": f"fwd_ret_{h}w" for h in sorted((*cfg.extra_horizons, cfg.horizon))}
    horizons[f"{cfg.horizon}w"] = "fwd_ret"
    horizons = {k: v for k, v in horizons.items() if v in train.columns}
    dec = decay(train, feats, horizons)
    table = table.sort_values("ic_t", key=abs, ascending=False)
    years = [c for c in table.columns if c.isdigit()]
    shown = table[["ic_mean", "ic_t", "hit_rate", *years]].astype(float)
    print("\nIC vs the 4-week target (sorted by |t|):")
    print(shown.to_string(float_format=lambda v: f"{v:+.3f}"))
    print("\nDecay: mean IC against raw forward returns")
    print(dec.loc[table.index].to_string(float_format=lambda v: f"{v:+.3f}"))

    corr = rank_correlation(train, feats)
    clusters = greedy_clusters(table["ic_t"].astype(float).abs(), corr, THRESHOLD)
    print(f"\nClusters (|rho| >= {THRESHOLD}), leader first:")
    for leader, members in clusters:
        t = table.loc[leader, "ic_t"]
        print(f"  {leader:<16} t {t:+.2f}" + (f"  <- {', '.join(members)}" if members else ""))
    leaders = [c[0] for c in clusters]
    v = vif(corr.loc[leaders, leaders])
    print("\nVIF of leaders: " + "  ".join(f"{f} {x:.1f}" for f, x in v.items()))

    out = EXPERIMENTS_DIR / "_screen"
    out.mkdir(parents=True, exist_ok=True)
    ics.to_parquet(out / "weekly_ic.parquet")
    corr.to_parquet(out / "rank_correlation.parquet")
    (out / "screen.json").write_text(
        json.dumps(
            {
                "summary": table.astype(float).round(5).to_dict(orient="index"),
                "decay": dec.round(5).to_dict(orient="index"),
                "clusters": [{"leader": ld, "members": m} for ld, m in clusters],
                "vif": v.round(3).to_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
