"""Academy quiz answers (plan §13)

Revision ID: 0010_academy
Revises: 0009_scans
Create Date: 2026-10-07
"""

from __future__ import annotations

from typing import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0010_academy"
down_revision: str | None = "0009_scans"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "academy_attempts",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("organization_id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("item_id", sa.String(length=32), nullable=False),
        sa.Column("level", sa.Integer(), nullable=False),
        sa.Column("cell", sa.String(length=32), nullable=False),
        sa.Column("answer", sa.String(length=32), nullable=False),
        sa.Column("correct", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["organization_id"], ["organizations.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_academy_attempts_organization_id", "academy_attempts", ["organization_id"], unique=False)
    op.create_index("ix_academy_attempts_user_time", "academy_attempts", ["user_id", "created_at"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_academy_attempts_user_time", table_name="academy_attempts")
    op.drop_index("ix_academy_attempts_organization_id", table_name="academy_attempts")
    op.drop_table("academy_attempts")
