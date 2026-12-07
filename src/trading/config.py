"""Project settings: non-secret parameters from config.yaml, secrets from the environment."""

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config.yaml"
FEEDS = ("sip", "iex")


@dataclass(frozen=True)
class Settings:
    feed: str
    start_date: date
    universe: dict[str, list[str]]

    @property
    def symbols(self) -> list[str]:
        """Every symbol in the universe, de-duplicated, in config order."""
        return list(dict.fromkeys(s for group in self.universe.values() for s in group))


def load_settings(path: Path = CONFIG_PATH) -> Settings:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    alpaca = raw["alpaca"]
    feed = alpaca["feed"]
    if feed not in FEEDS:
        raise ValueError(f"alpaca.feed must be one of {FEEDS}, got {feed!r}")
    start = alpaca["start_date"]
    if not isinstance(start, date):
        start = date.fromisoformat(str(start))
    universe = {
        name: [str(s).strip().upper() for s in symbols]
        for name, symbols in (raw.get("universe") or {}).items()
    }
    if not any(universe.values()):
        raise ValueError("config.yaml universe has no symbols")
    return Settings(feed=feed, start_date=start, universe=universe)


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"{name} is not set. Fill it in .env and run with: uv run --env-file .env ..."
        )
    return value
