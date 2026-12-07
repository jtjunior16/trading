"""add daily_bars table

One row per symbol, trading day and price adjustment, loaded from Alpaca.
`adjustment` is 'raw' (as traded) or 'all' (split- and dividend-adjusted).
Adjusted history changes whenever a new dividend or split happens, which is
why both versions are stored and the adjustment is part of the primary key.

Revision ID: f03a57ffe1fd
Revises:
Create Date: 2026-12-07 11:57:57.397281

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "f03a57ffe1fd"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "daily_bars",
        sa.Column("symbol", sa.String(16), nullable=False),
        sa.Column("date", sa.Date, nullable=False),
        sa.Column("adjustment", sa.String(8), nullable=False),
        sa.Column("open", sa.Numeric(18, 6), nullable=False),
        sa.Column("high", sa.Numeric(18, 6), nullable=False),
        sa.Column("low", sa.Numeric(18, 6), nullable=False),
        sa.Column("close", sa.Numeric(18, 6), nullable=False),
        # Numeric, not integer: split-adjusted volume can be fractional.
        sa.Column("volume", sa.Numeric(20, 4), nullable=False),
        sa.Column("trade_count", sa.BigInteger, nullable=True),
        sa.Column("vwap", sa.Numeric(18, 6), nullable=True),
        sa.Column("feed", sa.String(8), nullable=False),
        sa.Column(
            "loaded_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.PrimaryKeyConstraint("symbol", "date", "adjustment", name="pk_daily_bars"),
        sa.CheckConstraint("adjustment IN ('raw', 'all')", name="ck_daily_bars_adjustment"),
        sa.CheckConstraint("feed IN ('sip', 'iex')", name="ck_daily_bars_feed"),
    )
    # Backtests read one date range across many symbols.
    op.create_index("ix_daily_bars_date", "daily_bars", ["date"])


def downgrade() -> None:
    op.drop_index("ix_daily_bars_date", table_name="daily_bars")
    op.drop_table("daily_bars")
