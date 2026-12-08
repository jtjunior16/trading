"""add corporate_actions table

Alpaca corporate actions that end or rename a listing, for S&P 500 member
tickers: cash mergers, stock mergers, stock-and-cash mergers, name changes and
worthless removals. One row per Alpaca action (id = Alpaca's UUID), normalized:

- symbol: the security the action applies to (acquiree, old symbol, or removed).
- new_symbol: the acquirer (mergers) or the new symbol (name changes).
- cash_rate: cash per share received; stock_rate: acquirer shares per share.

Alpaca's coverage starts in mid-2019. Fully replaced on each load.

Revision ID: ebd94f51a135
Revises: 2f456ef1e451
Create Date: 2026-12-07 17:49:56.996402

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "ebd94f51a135"
down_revision: str | Sequence[str] | None = "2f456ef1e451"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TYPES = ("cash_merger", "stock_merger", "stock_and_cash_merger", "name_change", "worthless_removal")


def upgrade() -> None:
    op.create_table(
        "corporate_actions",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("type", sa.String(32), nullable=False),
        sa.Column("symbol", sa.String(32), nullable=False),
        sa.Column("cusip", sa.String(16)),
        sa.Column("new_symbol", sa.String(32)),
        sa.Column("new_cusip", sa.String(16)),
        sa.Column("cash_rate", sa.Numeric(18, 6)),
        sa.Column("stock_rate", sa.Numeric(18, 8)),
        sa.Column("process_date", sa.Date, nullable=False),
        sa.Column("effective_date", sa.Date),
        sa.Column("payable_date", sa.Date),
        sa.Column(
            "loaded_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint(
            "type IN (" + ", ".join(f"'{t}'" for t in TYPES) + ")",
            name="ck_corporate_actions_type",
        ),
    )
    op.create_index("ix_corporate_actions_symbol", "corporate_actions", ["symbol"])


def downgrade() -> None:
    op.drop_index("ix_corporate_actions_symbol", table_name="corporate_actions")
    op.drop_table("corporate_actions")
