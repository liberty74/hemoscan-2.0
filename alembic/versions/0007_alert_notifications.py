"""Panic Room notification journal (plan §8)

Revision ID: 0007_alert_notifications
Revises: 0006_auth_sessions
Create Date: 2026-10-05
"""

from __future__ import annotations

from typing import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0007_alert_notifications"
down_revision: str | None = "0006_auth_sessions"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "alert_notifications",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("organization_id", sa.Uuid(), nullable=False),
        sa.Column("alert_pk", sa.Uuid(), nullable=False),
        sa.Column("level", sa.Integer(), nullable=False),
        sa.Column("channel", sa.String(length=16), nullable=False),
        sa.Column("recipient", sa.String(length=128), nullable=False),
        sa.Column("recipient_key", sa.String(length=64), nullable=False),
        sa.Column("delivered", sa.Boolean(), nullable=False),
        sa.Column("error", sa.String(length=500), nullable=True),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["organization_id"], ["organizations.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["alert_pk"], ["alerts.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_alert_notifications_organization_id", "alert_notifications", ["organization_id"], unique=False
    )
    op.create_index(
        "ix_alert_notifications_alert_level", "alert_notifications", ["alert_pk", "level"], unique=False
    )


def downgrade() -> None:
    op.drop_index("ix_alert_notifications_alert_level", table_name="alert_notifications")
    op.drop_index("ix_alert_notifications_organization_id", table_name="alert_notifications")
    op.drop_table("alert_notifications")
