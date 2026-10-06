"""Multi-field scans: one slide, many field cases (plan §2, §6)

Revision ID: 0009_scans
Revises: 0008_case_acquisition
Create Date: 2026-10-06
"""

from __future__ import annotations

from typing import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0009_scans"
down_revision: str | None = "0008_case_acquisition"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "scans",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("organization_id", sa.Uuid(), nullable=False),
        sa.Column("scan_id", sa.String(length=64), nullable=False),
        sa.Column("sample_id", sa.String(length=64), nullable=False),
        sa.Column("patient_id", sa.Uuid(), nullable=False),
        sa.Column("microscope_id", sa.String(length=64), nullable=False),
        sa.Column("stain", sa.String(length=64), nullable=True),
        sa.Column("magnification", sa.String(length=32), nullable=True),
        sa.Column("device_id", sa.String(length=32), nullable=True),
        sa.Column("created_by_user_id", sa.Uuid(), nullable=False),
        sa.Column("closed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["organization_id"], ["organizations.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["patient_id"], ["patients.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["created_by_user_id"], ["users.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("organization_id", "scan_id", name="uq_scans_org_scan_id"),
    )
    op.create_index("ix_scans_organization_id", "scans", ["organization_id"], unique=False)
    op.create_index("ix_scans_sample_id", "scans", ["sample_id"], unique=False)
    op.add_column("cases", sa.Column("scan_pk", sa.Uuid(), nullable=True))
    op.add_column("cases", sa.Column("field_index", sa.Integer(), nullable=True))
    op.create_foreign_key("fk_cases_scan_pk_scans", "cases", "scans", ["scan_pk"], ["id"], ondelete="RESTRICT")
    op.create_index("ix_cases_scan_pk", "cases", ["scan_pk"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_cases_scan_pk", table_name="cases")
    op.drop_constraint("fk_cases_scan_pk_scans", "cases", type_="foreignkey")
    op.drop_column("cases", "field_index")
    op.drop_column("cases", "scan_pk")
    op.drop_index("ix_scans_sample_id", table_name="scans")
    op.drop_index("ix_scans_organization_id", table_name="scans")
    op.drop_table("scans")
