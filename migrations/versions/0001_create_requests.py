"""Create the requests table."""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "requests",
        sa.Column("id", sa.Uuid, primary_key=True),
        sa.Column("tenant", sa.Text, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("model_requested", sa.Text, nullable=False),
        sa.Column("model_used", sa.Text),
        sa.Column("upstream", sa.Text, nullable=False),
        sa.Column("tokens_in", sa.BigInteger),
        sa.Column("tokens_out", sa.BigInteger),
        sa.Column("cached_tokens", sa.BigInteger),
        sa.Column("cost_usd", sa.Numeric),
        sa.Column("latency_ms", sa.Double, nullable=False),
        sa.Column("strategies", sa.ARRAY(sa.Text), nullable=False),
        sa.Column("status", sa.Text, nullable=False),
    )
    op.create_index("ix_requests_tenant_created_at", "requests", ["tenant", "created_at"])


def downgrade() -> None:
    op.drop_table("requests")
