"""Virtual council: store agent opinions beside the sealed bundle

Revision ID: 0003_virtual_council
Revises: 0002_hemovault_security
Create Date: 2026-07-28
"""

from __future__ import annotations

from typing import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_virtual_council"
down_revision: str | None = "0002_hemovault_security"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "council_runs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("organization_id", sa.Uuid(), nullable=False),
        sa.Column("case_pk", sa.Uuid(), nullable=False),
        sa.Column("requested_by_user_id", sa.Uuid(), nullable=False),
        # Binds the opinions to one exact revision of the evidence, so a
        # re-analysed case makes them visibly stale rather than quietly wrong.
        sa.Column("bundle_sha256", sa.String(length=64), nullable=False),
        sa.Column("model", sa.String(length=64), nullable=False),
        sa.Column(
            "status",
            sa.Enum(
                "completed",
                "blocked",
                "failed",
                name="councilstatus",
                native_enum=False,
                length=48,
            ),
            nullable=False,
        ),
        sa.Column("result", sa.JSON(), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=False),
        sa.Column("output_tokens", sa.Integer(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["case_pk"], ["cases.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["organization_id"], ["organizations.id"], ondelete="RESTRICT"
        ),
        sa.ForeignKeyConstraint(
            ["requested_by_user_id"], ["users.id"], ondelete="RESTRICT"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_council_case_created", "council_runs", ["case_pk", "created_at"]
    )
    op.create_index(
        "ix_council_org_status", "council_runs", ["organization_id", "status"]
    )
    op.create_index(
        op.f("ix_council_runs_bundle_sha256"), "council_runs", ["bundle_sha256"]
    )
    op.create_index(op.f("ix_council_runs_case_pk"), "council_runs", ["case_pk"])
    op.create_index(
        op.f("ix_council_runs_organization_id"), "council_runs", ["organization_id"]
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_council_runs_organization_id"), table_name="council_runs")
    op.drop_index(op.f("ix_council_runs_case_pk"), table_name="council_runs")
    op.drop_index(op.f("ix_council_runs_bundle_sha256"), table_name="council_runs")
    op.drop_index("ix_council_org_status", table_name="council_runs")
    op.drop_index("ix_council_case_created", table_name="council_runs")
    op.drop_table("council_runs")
