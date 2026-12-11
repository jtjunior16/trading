"""Cached access to the experiment store and the glossary for the dashboard pages.

The experiments folder defaults to data/processed/experiments/ and can be
pointed elsewhere with TRADING_EXPERIMENTS_DIR (used by the tests). Caches are
keyed on the folder's latest modification time, so a new run shows up on the
next page load.
"""

import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from trading.config import ROOT
from trading.glossary import TERMS, Term, feature_terms, help_text
from trading.modeling import experiments as ex
from trading.modeling.run import EXPERIMENTS_DIR

DECISIONS = ROOT / "docs" / "decisions.md"


def experiments_dir() -> Path:
    return Path(os.environ.get("TRADING_EXPERIMENTS_DIR", EXPERIMENTS_DIR))


def _stamp(root: Path) -> float:
    if not root.exists():
        return 0.0
    return max((p.stat().st_mtime for p in root.rglob("*")), default=0.0)


@st.cache_data(show_spinner=False)
def _runs(root: str, stamp: float) -> list[ex.Run]:
    return ex.list_runs(Path(root))


def runs() -> list[ex.Run]:
    root = experiments_dir()
    return _runs(str(root), _stamp(root))


def run_by_name() -> dict[str, ex.Run]:
    return {r.name: r for r in runs()}


@st.cache_data(show_spinner=False)
def _weekly_ic(root: str, name: str, stamp: float) -> pd.Series:
    return ex.weekly_ic(next(r for r in ex.list_runs(Path(root)) if r.name == name))


def weekly_ic(name: str) -> pd.Series:
    root = experiments_dir()
    return _weekly_ic(str(root), name, _stamp(root))


@st.cache_data(show_spinner=False)
def _prediction_correlation(root: str, names: tuple[str, ...], stamp: float) -> pd.DataFrame:
    by = {r.name: r for r in ex.list_runs(Path(root))}
    return ex.prediction_correlation([by[n] for n in names])


def prediction_correlation(names: list[str]) -> pd.DataFrame:
    root = experiments_dir()
    return _prediction_correlation(str(root), tuple(names), _stamp(root))


@st.cache_data(show_spinner=False)
def all_feature_terms() -> dict[str, Term]:
    try:
        from trading.modeling.dataset import load_modeling_config

        return feature_terms(load_modeling_config().features)
    except Exception:  # noqa: BLE001 - the glossary still works without the config
        return {}


def tip(key: str) -> str:
    """Hover text for a metric, term or feature."""
    return help_text(key, all_feature_terms())


def label(key: str) -> str:
    t = TERMS.get(key) or all_feature_terms().get(key)
    return t.label if t else key


def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:  # noqa: BLE001 - older Streamlit or no browser context
        return False


def decisions() -> list[dict]:
    """Entries of docs/decisions.md: date, title, body (newest first, as written)."""
    if not DECISIONS.exists():
        return []
    text = DECISIONS.read_text(encoding="utf-8")
    parts = re.split(r"^## ", text, flags=re.M)[1:]
    out = []
    for part in parts:
        head, _, body = part.partition("\n")
        date, _, title = head.partition(": ")
        out.append({"date": date.strip(), "title": title.strip(), "body": body.strip()})
    return out
