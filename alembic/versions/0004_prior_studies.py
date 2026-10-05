"""Prior studies: laboratory results imported from CSV, with no smear

Revision ID: 0004_prior_studies
Revises: 0003_virtual_council
Create Date: 2026-07-29
"""

from __future__ import annotations

from typing import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004_prior_studies"
down_revision: str | None = "0003_virtual_council"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "prior_studies",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("organization_id", sa.Uuid(), nullable=False),
        sa.Column("patient_id", sa.Uuid(), nullable=False),
        sa.Column("imported_by_user_id", sa.Uuid(), nullable=False),
        # When the sample was taken, not when the row was loaded.
        sa.Column("collected_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("cbc_hb", sa.Float(), nullable=True),
        sa.Column("cbc_mcv", sa.Float(), nullable=True),
        sa.Column("cbc_mch", sa.Float(), nullable=True),
        sa.Column("cbc_wbc", sa.Float(), nullable=True),
        sa.Column("cbc_plt", sa.Float(), nullable=True),
        sa.Column("source", sa.String(length=128), nullable=False),
        sa.Column("note", sa.String(length=512), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["organization_id"], ["organizations.id"], ondelete="RESTRICT"
        ),
        sa.ForeignKeyConstraint(["patient_id"], ["patients.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(
            ["imported_by_user_id"], ["users.id"], ondelete="RESTRICT"
        ),
        sa.PrimaryKeyConstraint("id"),
        # Re-importing the same export is a routine mistake; without this it
        # would silently double every point on the patient's timeline.
        sa.UniqueConstraint(
            "organization_id",
            "patient_id",
            "collected_at",
            "source",
            name="uq_prior_studies_patient_time_source",
        ),
    )
    op.create_index(
        "ix_prior_studies_patient_time", "prior_studies", ["patient_id", "collected_at"]
    )
    op.create_index(
        op.f("ix_prior_studies_organization_id"), "prior_studies", ["organization_id"]
    )
    op.create_index(op.f("ix_prior_studies_patient_id"), "prior_studies", ["patient_id"])


def downgrade() -> None:
    op.drop_index(op.f("ix_prior_studies_patient_id"), table_name="prior_studies")
    op.drop_index(op.f("ix_prior_studies_organization_id"), table_name="prior_studies")
    op.drop_index("ix_prior_studies_patient_time", table_name="prior_studies")
    op.drop_table("prior_studies")
