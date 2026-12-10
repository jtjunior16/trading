"""Build the modeling dataset: one row per (week, stock), features + target + train/test split.

Run: uv run --env-file .env python -m trading.modeling.dataset

Settings come from config.yaml `modeling`. Rows are S&P 500 members on each
week's last trading day (point in time) that have a close that week and a
forward return. Columns:
- date: the week's last trading day (the signal date).
- symbol.
- split: train, gap or test. test = weeks on or after `test_start`; gap =
  earlier weeks whose target window reaches into the test period (dropped
  from training so no test-period return is learned); train = the rest.
- target_end: the day the target's holding period ends (for purging in
  cross-validation).
- fwd_ret: the raw forward return (see `targets`).
- target: fwd_ret normalised across that week's rows (rank by default).
- sector: the stock's Fama-French 12 industry (1-12, from its SEC SIC code;
  trading.sectors). A label, not a feature: models decide how to use it.
- fwd_ret_<h>w: raw forward returns at the `extra_horizons` (e.g. 1 and 12
  weeks), for the feature screen's decay table. Blank where that window ends
  in the test period on a pre-test row, so no test-period return leaks out.
- one column per feature (see `features`).

Writes data/processed/features/dataset.parquet and dataset_manifest.json
(gitignored; rerun to regenerate).
"""

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
import sqlalchemy as sa
import yaml

from trading.config import CONFIG_PATH, ROOT, load_settings, require_env
from trading.data import load_fields, load_membership
from trading.delistings import delist_return_series, load_delistings
from trading.fundamentals import load_facts
from trading.load_fundamentals import load_edgar_config
from trading.modeling.features import (
    FeatureSpec,
    compute_features,
    expand_specs,
    market_symbols_needed,
)
from trading.modeling.panel import Panel, build_panel
from trading.modeling.targets import forward_returns
from trading.modeling.transforms import normalize
from trading.sectors import symbol_sectors

OUT_DIR = ROOT / "data" / "processed" / "features"
SPLITS = ("train", "gap", "test")
META = ("date", "symbol", "split", "target_end", "fwd_ret", "target", "sector")


@dataclass(frozen=True)
class ModelingConfig:
    frequency: str
    test_start: date
    horizon: int
    target_normalize: str
    feature_normalize: str
    clip: tuple[float, float] | None
    features: list[FeatureSpec]
    raw: dict  # the config section as written, for the manifest
    extra_horizons: tuple[int, ...] = ()


def parse_modeling_config(section: dict) -> ModelingConfig:
    target = section.get("target") or {}
    cs = section.get("cross_section") or {}
    test_start = section["test_start"]
    if not isinstance(test_start, date):
        test_start = date.fromisoformat(str(test_start))
    clip = cs.get("winsorize", [0.01, 0.99])
    return ModelingConfig(
        frequency=section.get("frequency", "W-FRI"),
        test_start=test_start,
        horizon=int(target.get("horizon_weeks", 4)),
        target_normalize=target.get("normalize", "rank"),
        feature_normalize=cs.get("normalize", "zscore"),
        clip=tuple(clip) if clip else None,
        features=expand_specs(section.get("features") or {}),
        raw=section,
        extra_horizons=tuple(int(h) for h in target.get("extra_horizons") or ()),
    )


def load_modeling_config(path=CONFIG_PATH) -> ModelingConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return parse_modeling_config(raw["modeling"])


def feature_columns(df: pd.DataFrame) -> list[str]:
    """The dataset's feature columns: everything but the row keys, split and targets."""
    return [c for c in df.columns if c not in META and not c.startswith("fwd_ret")]


def split_labels(weeks: pd.DatetimeIndex, target_end: pd.Series, test_start: date) -> pd.Series:
    start = pd.Timestamp(test_start)
    labels = np.where(weeks >= start, "test", np.where(target_end >= start, "gap", "train"))
    return pd.Series(labels, index=weeks, name="split")


def build_dataset(
    panel: Panel, cfg: ModelingConfig, delist_returns: pd.Series | dict | None = None
) -> pd.DataFrame:
    """The long table described in the module docstring."""
    feats = compute_features(panel, cfg.features, cfg.feature_normalize, cfg.clip)
    fwd, ends = forward_returns(panel, cfg.horizon, delist_returns)
    valid = panel.tradable & panel.close.notna() & fwd.notna()
    target = normalize(fwd, mask=valid, method=cfg.target_normalize, clip=None)
    rows, cols = np.nonzero(valid.to_numpy())
    weeks = panel.weeks
    splits = split_labels(weeks, ends, cfg.test_start)
    data = {
        "date": weeks[rows],
        "symbol": valid.columns[cols],
        "split": splits.to_numpy()[rows],
        "target_end": ends.to_numpy()[rows],
        "fwd_ret": fwd.to_numpy()[rows, cols],
        "target": target.to_numpy()[rows, cols],
        "sector": panel.sector.reindex(valid.columns).to_numpy()[cols],
    }
    start = pd.Timestamp(cfg.test_start)
    for h in cfg.extra_horizons:
        fwd_h, ends_h = forward_returns(panel, h, delist_returns)
        leaks = (weeks < start) & (ends_h >= start).to_numpy()
        keep = pd.Series(~leaks, index=fwd_h.index)
        data[f"fwd_ret_{h}w"] = fwd_h.where(keep, axis=0).to_numpy()[rows, cols]
    for name, x in feats.items():
        if isinstance(x, pd.Series):
            data[name] = x.reindex(weeks).to_numpy()[rows]
        else:
            data[name] = x.reindex(index=weeks, columns=valid.columns).to_numpy()[rows, cols]
    df = pd.DataFrame(data)
    df["split"] = pd.Categorical(df["split"], categories=SPLITS)
    return df.sort_values(["date", "symbol"], ignore_index=True)


def load_panel(engine: sa.Engine, start: date, market: list[str], freq: str):
    """Panel for every S&P 500 member since `start` plus `market` symbols, and delisting returns."""
    with engine.connect() as conn:
        periods = load_membership(conn, since=start)
        stocks = sorted(set(periods["symbol"]) - set(market))
        symbols = stocks + market
        adj = load_fields(conn, ["close"], symbols, start=start)
        raw = load_fields(conn, ["close", "volume"], symbols, start=start, adjustment="raw")
        delistings = load_delistings(conn, since=start)
        facts, ciks = load_facts(conn)
    close = adj["close"].dropna(axis=1, how="all")
    edgar = load_edgar_config()
    symbol_cik = {
        s: int(c) for s, c in ciks[["symbol", "cik"]].itertuples(index=False) if pd.notna(c)
    }
    sector = symbol_sectors(ciks, edgar.get("sector_overrides"))
    panel = build_panel(
        close,
        raw["close"].reindex(index=close.index),
        raw["volume"].reindex(index=close.index),
        periods,
        [s for s in stocks if s in close.columns],
        market,
        freq,
        facts=facts,
        symbol_cik=symbol_cik,
        sector=sector,
    )
    return panel, delist_return_series(delistings)


def manifest(df: pd.DataFrame, cfg: ModelingConfig, seconds: float) -> dict:
    blob = json.dumps(cfg.raw, sort_keys=True, default=str).encode()
    features = [s.name for s in cfg.features]
    return {
        "built_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "config_hash": hashlib.sha256(blob).hexdigest()[:12],
        "config": cfg.raw,
        "rows": len(df),
        "rows_by_split": df["split"].value_counts().reindex(SPLITS).astype(int).to_dict(),
        "date_range": [str(df["date"].min().date()), str(df["date"].max().date())],
        "symbols": int(df["symbol"].nunique()),
        "features": features,
        "feature_coverage": {f: round(float(df[f].notna().mean()), 4) for f in features},
        "build_seconds": round(seconds, 1),
    }


def main() -> None:
    t0 = time.perf_counter()
    settings = load_settings()
    cfg = load_modeling_config()
    market = market_symbols_needed(cfg.features)
    engine = sa.create_engine(require_env("DATABASE_URL"))
    panel, delist = load_panel(engine, settings.start_date, market, cfg.frequency)
    print(
        f"Panel: {len(panel.weeks)} weeks x {panel.close.shape[1]} stocks, market symbols {market}"
    )
    df = build_dataset(panel, cfg, delist)
    info = manifest(df, cfg, time.perf_counter() - t0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_DIR / "dataset.parquet", index=False)
    (OUT_DIR / "dataset_manifest.json").write_text(
        json.dumps(info, indent=2, default=str), encoding="utf-8"
    )
    print(
        f"{info['rows']:,} rows, {info['symbols']} stocks, {info['date_range'][0]} to "
        f"{info['date_range'][1]}; by split: {info['rows_by_split']}"
    )
    print(f"{len(info['features'])} features; coverage (share of rows with a value):")
    for name, cov in info["feature_coverage"].items():
        print(f"  {name:<22} {cov:6.1%}")
    print(f"Saved to {OUT_DIR.relative_to(ROOT)} in {info['build_seconds']} s")


if __name__ == "__main__":
    main()
