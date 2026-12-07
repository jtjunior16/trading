from datetime import date

import pytest

from trading.config import load_settings


def _write(tmp_path, body):
    p = tmp_path / "config.yaml"
    p.write_text(body, encoding="utf-8")
    return p


def test_project_config_loads():
    s = load_settings()
    assert s.feed in ("sip", "iex")
    assert "SPY" in s.symbols
    assert len(s.symbols) == len(set(s.symbols))


def test_symbols_flattened_deduplicated_uppercased(tmp_path):
    p = _write(
        tmp_path,
        "alpaca:\n  feed: sip\n  start_date: 2016-01-01\n"
        "universe:\n  a: [spy, QQQ]\n  b: [SPY, gld]\n",
    )
    s = load_settings(p)
    assert s.symbols == ["SPY", "QQQ", "GLD"]
    assert s.start_date == date(2016, 1, 1)


def test_bad_feed_rejected(tmp_path):
    p = _write(tmp_path, "alpaca:\n  feed: otc\n  start_date: 2016-01-01\nuniverse:\n  a: [SPY]\n")
    with pytest.raises(ValueError, match="feed"):
        load_settings(p)


def test_empty_universe_rejected(tmp_path):
    p = _write(tmp_path, "alpaca:\n  feed: sip\n  start_date: 2016-01-01\nuniverse:\n  a: []\n")
    with pytest.raises(ValueError, match="no symbols"):
        load_settings(p)
