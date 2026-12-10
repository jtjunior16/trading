"""Load SEC EDGAR fundamentals for S&P 500 members into Postgres.

Run: uv run --env-file .env python -m trading.load_fundamentals [--refresh]

Steps: map every member since alpaca.start_date to a CIK (trading.edgar_ciks),
fetch each CIK's submissions (name, SIC) and XBRL company facts (cached in
data/raw/edgar/; --refresh refetches), keep the first-filed value per item and
period (trading.edgar), then replace the company_ciks and fundamentals tables
and print a coverage report. Needs sp500_membership loaded first
(trading.load_sp500) and SEC_USER_AGENT in .env.
"""

import argparse
import time
from datetime import timedelta

import pandas as pd
import sqlalchemy as sa
import yaml

from trading.config import CONFIG_PATH, load_settings, require_env
from trading.edgar import SecClient, company_profile, filer_years, parse_company_facts
from trading.edgar_ciks import membership_years, parse_cik_lookup, resolve_ciks, suspect_matches

HISTORY_BEFORE_START = timedelta(days=730)  # two years of filings before the first bar, for TTM
CIK_COLUMNS = ["symbol", "cik", "match", "name", "sec_name", "sic", "sic_description"]
FACT_TABLE_COLUMNS = [
    "cik",
    "item",
    "period_start",
    "period_end",
    "form",
    "filed",
    "value",
    "tag",
    "unit",
    "accn",
]


def load_edgar_config(path=CONFIG_PATH) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")).get("edgar") or {}
    if not cfg.get("items"):
        raise ValueError("config.yaml edgar.items is empty")
    return cfg


def load_members(conn, since) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(members: symbol, name, wiki_cik; periods: symbol, start_date, end_date) since `since`."""
    periods = pd.read_sql(
        sa.text(
            "SELECT symbol, name, start_date, end_date, cik FROM sp500_membership "
            "WHERE end_date IS NULL OR end_date > :since"
        ),
        conn,
        params={"since": since},
    )
    members = (
        periods.sort_values("start_date", na_position="first")
        .groupby("symbol", as_index=False)
        .agg(name=("name", "last"), wiki_cik=("cik", "last"))
    )
    members["wiki_cik"] = pd.to_numeric(members["wiki_cik"], errors="coerce")
    return members, periods


def facts_for(
    client: SecClient, ciks: list[int], items: dict, min_filed
) -> tuple[pd.DataFrame, dict]:
    """First-filed facts for every CIK, and counts of what was dropped."""
    frames, dropped = [], {"no_facts": 0, "filed_before_end": 0}
    for i, cik in enumerate(ciks, 1):
        facts = client.company_facts(cik)
        if facts is None:
            dropped["no_facts"] += 1
            continue
        df = parse_company_facts(facts, items)
        df = df[pd.to_datetime(df["filed"]) >= pd.Timestamp(min_filed)]
        bad = pd.to_datetime(df["filed"]) < pd.to_datetime(df["period_end"])
        dropped["filed_before_end"] += int(bad.sum())
        frames.append(df[~bad].assign(cik=cik))
        if i % 100 == 0:
            print(f"  parsed {i}/{len(ciks)} companies", flush=True)
    facts = (
        pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=FACT_TABLE_COLUMNS)
    )
    return facts[FACT_TABLE_COLUMNS], dropped


def write_tables(conn, ciks: pd.DataFrame, facts: pd.DataFrame) -> None:
    """Replace both tables in the caller's transaction."""
    conn.execute(sa.text("DELETE FROM fundamentals"))
    conn.execute(sa.text("DELETE FROM company_ciks"))
    c = ciks[CIK_COLUMNS].astype(object).where(ciks[CIK_COLUMNS].notna(), None)
    if len(c):
        conn.execute(
            sa.text(
                "INSERT INTO company_ciks (symbol, cik, match, name, sec_name, sic, "
                "sic_description) VALUES (:symbol, :cik, :match, :name, :sec_name, :sic, "
                ":sic_description)"
            ),
            c.to_dict(orient="records"),
        )
    if len(facts):
        f = facts.astype(object).where(facts.notna(), None)
        conn.execute(
            sa.text(
                "INSERT INTO fundamentals (cik, item, period_start, period_end, form, filed, "
                "value, tag, unit, accn) VALUES (:cik, :item, :period_start, :period_end, :form, "
                ":filed, :value, :tag, :unit, :accn)"
            ),
            f.to_dict(orient="records"),
        )


def coverage(ciks: pd.DataFrame, facts: pd.DataFrame, periods: pd.DataFrame, items: list[str]):
    """Per item: share of member-years (2016 on) with at least one value filed that year."""
    years = membership_years(periods)
    by_cik = ciks.dropna(subset=["cik"]).set_index("symbol")["cik"].astype(int)
    filed_years = (
        facts.assign(year=pd.to_datetime(facts["filed"]).dt.year)
        .groupby(["item", "cik"])["year"]
        .agg(set)
    )
    rows = {}
    total = sum(len(y) for y in years.values())
    for item in items:
        hit = 0
        for sym, yrs in years.items():
            cik = by_cik.get(sym)
            if cik is None:
                continue
            hit += len(yrs & filed_years.get((item, cik), set()))
        rows[item] = hit / total if total else float("nan")
    return pd.Series(rows, name="member_years_covered")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refresh", action="store_true", help="refetch everything from the SEC")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    settings = load_settings()
    cfg = load_edgar_config()
    items = cfg["items"]
    overrides = {
        str(k): (int(v) if v is not None else None)
        for k, v in (cfg.get("cik_overrides") or {}).items()
    }
    engine = sa.create_engine(require_env("DATABASE_URL"))
    with engine.connect() as conn:
        members, periods = load_members(conn, settings.start_date)
    client = SecClient(refresh=args.refresh)

    lookup = parse_cik_lookup(client.cik_lookup_text())
    resolved = resolve_ciks(
        members,
        membership_years(periods),
        lookup,
        overrides,
        lambda cik: filer_years(client.submissions(cik)),
    )
    ciks = sorted(set(resolved["cik"].dropna().astype(int)))
    profiles = pd.DataFrame([{"cik": c, **company_profile(client.submissions(c))} for c in ciks])
    resolved = resolved.merge(profiles, on="cik", how="left") if len(profiles) else resolved
    print(
        f"{len(members)} members since {settings.start_date}: "
        + ", ".join(f"{k} {v}" for k, v in resolved["match"].value_counts().items())
    )
    unsettled = resolved[resolved["match"].isin(["ambiguous", "unmatched"])]
    if len(unsettled):
        print("Need an override in config.yaml edgar.cik_overrides:")
        for r in unsettled.itertuples():
            print(f"  {r.symbol} ({r.name}) [{r.match}] candidates: {r.candidates or '-'}")
    sus = suspect_matches(resolved)
    if len(sus):
        print("Check these matches (SEC name shares few words with the member's name):")
        for r in sus.itertuples():
            print(f"  {r.symbol} {r.name!r} -> {r.cik} {r.sec_name!r} [{r.match}]")

    print(f"Fetching and parsing XBRL facts for {len(ciks)} companies ...", flush=True)
    facts, dropped = facts_for(client, ciks, items, settings.start_date - HISTORY_BEFORE_START)
    with engine.begin() as conn:
        write_tables(conn, resolved, facts)
    print(
        f"Wrote {len(resolved)} company_ciks rows and {len(facts):,} fundamentals rows "
        f"({dropped['no_facts']} CIKs without XBRL facts; {dropped['filed_before_end']} values "
        f"dated after their filing dropped). {client.requests} SEC requests, "
        f"{time.perf_counter() - t0:.0f} s."
    )
    cov = coverage(resolved, facts, periods, list(items))
    print("Coverage: share of member-years since 2016 with a value filed that year")
    for item, v in cov.items():
        print(f"  {item:<18} {v:6.1%}")
    tags = facts.groupby(["item", "tag"]).size().rename("rows")
    print("Rows by item and XBRL field:\n" + tags.to_string())


if __name__ == "__main__":
    main()
