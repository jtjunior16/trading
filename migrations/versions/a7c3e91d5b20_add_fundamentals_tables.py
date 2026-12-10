"""add company_ciks and fundamentals tables

SEC EDGAR fundamentals for S&P 500 members since 2016 (trading.load_fundamentals).

- company_ciks: one row per member symbol: its SEC CIK (Central Index Key; null
  when it has none), how the match was made, and the SEC's name, SIC industry
  code and description.
- fundamentals: one row per (cik, item, period): the FIRST value filed for that
  period in an original 10-Q/10-K/10-KT, with its filing date, so a backtest
  can use each number from the day it became public. Flows (revenue, income,
  cash flow) cover period_start..period_end; balance-sheet instants and share
  counts have period_start = period_end.

Both are fully replaced on each load.

Revision ID: a7c3e91d5b20
Revises: ebd94f51a135
Create Date: 2026-12-10 23:10:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "a7c3e91d5b20"
down_revision: str | Sequence[str] | None = "ebd94f51a135"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

MATCHES = ("override", "wikipedia", "name", "ambiguous", "unmatched", "none")


def upgrade() -> None:
    op.create_table(
        "company_ciks",
        sa.Column("symbol", sa.String(32), primary_key=True),
        sa.Column("cik", sa.Integer),
        sa.Column("match", sa.String(16), nullable=False),
        sa.Column("name", sa.Text),
        sa.Column("sec_name", sa.Text),
        sa.Column("sic", sa.Integer),
        sa.Column("sic_description", sa.Text),
        sa.Column(
            "loaded_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint(
            "match IN (" + ", ".join(f"'{m}'" for m in MATCHES) + ")",
            name="ck_company_ciks_match",
        ),
    )
    op.create_index("ix_company_ciks_cik", "company_ciks", ["cik"])
    op.create_table(
        "fundamentals",
        sa.Column("cik", sa.Integer, nullable=False),
        sa.Column("item", sa.String(32), nullable=False),
        sa.Column("period_start", sa.Date, nullable=False),
        sa.Column("period_end", sa.Date, nullable=False),
        sa.Column("form", sa.String(8), nullable=False),
        sa.Column("filed", sa.Date, nullable=False),
        sa.Column("value", sa.Float, nullable=False),
        sa.Column("tag", sa.String(160), nullable=False),
        sa.Column("unit", sa.String(16), nullable=False),
        sa.Column("accn", sa.String(32)),
        sa.Column(
            "loaded_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.PrimaryKeyConstraint("cik", "item", "period_start", "period_end"),
        sa.CheckConstraint("period_start <= period_end", name="ck_fundamentals_period"),
        sa.CheckConstraint("filed >= period_end", name="ck_fundamentals_filed_after_end"),
    )
    op.create_index("ix_fundamentals_cik_filed", "fundamentals", ["cik", "filed"])


def downgrade() -> None:
    op.drop_index("ix_fundamentals_cik_filed", table_name="fundamentals")
    op.drop_table("fundamentals")
    op.drop_index("ix_company_ciks_cik", table_name="company_ciks")
    op.drop_table("company_ciks")
