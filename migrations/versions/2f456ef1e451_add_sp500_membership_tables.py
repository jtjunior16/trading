"""add sp500 membership tables

sp500_changes: Wikipedia's "Historical components of the S&P 500" changes table,
as parsed (one row per "A replaced B"), kept for auditing.

sp500_membership: membership periods rebuilt from today's members and those
changes. A period is [start_date, end_date): start_date NULL = member since
before the first recorded change; end_date NULL = still a member. Sector,
sub-industry and CIK come from the current-members table, so they are only
filled for today's members.

Both tables are fully replaced on each load (Wikipedia history gets corrected).

Revision ID: 2f456ef1e451
Revises: f03a57ffe1fd
Create Date: 2026-12-07 13:35:33.244117

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "2f456ef1e451"
down_revision: str | Sequence[str] | None = "f03a57ffe1fd"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "sp500_changes",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("effective_date", sa.Date, nullable=False),
        sa.Column("added_ticker", sa.String(16)),
        sa.Column("added_name", sa.Text),
        sa.Column("removed_ticker", sa.String(16)),
        sa.Column("removed_name", sa.Text),
        sa.Column("reason", sa.Text),
        sa.Column(
            "loaded_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint(
            "added_ticker IS NOT NULL OR removed_ticker IS NOT NULL",
            name="ck_sp500_changes_has_ticker",
        ),
    )
    op.create_index("ix_sp500_changes_effective_date", "sp500_changes", ["effective_date"])

    op.create_table(
        "sp500_membership",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("symbol", sa.String(16), nullable=False),
        sa.Column("start_date", sa.Date),
        sa.Column("end_date", sa.Date),
        sa.Column("name", sa.Text),
        sa.Column("sector", sa.Text),
        sa.Column("sub_industry", sa.Text),
        sa.Column("cik", sa.String(10)),
        sa.Column(
            "loaded_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint(
            "start_date IS NULL OR end_date IS NULL OR end_date > start_date",
            name="ck_sp500_membership_dates",
        ),
    )
    op.create_index("ix_sp500_membership_symbol", "sp500_membership", ["symbol"])


def downgrade() -> None:
    op.drop_index("ix_sp500_membership_symbol", table_name="sp500_membership")
    op.drop_table("sp500_membership")
    op.drop_index("ix_sp500_changes_effective_date", table_name="sp500_changes")
    op.drop_table("sp500_changes")
