"""Record which provider answered and how many tokens went on reasoning."""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("requests", sa.Column("provider", sa.Text))
    op.add_column("requests", sa.Column("reasoning_tokens", sa.BigInteger))


def downgrade() -> None:
    op.drop_column("requests", "reasoning_tokens")
    op.drop_column("requests", "provider")
