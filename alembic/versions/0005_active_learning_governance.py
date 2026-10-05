"""Governed Active Learning, Golden Dataset and shadow candidates

Revision ID: 0005_active_learning_governance
Revises: 0004_prior_studies
Create Date: 2026-07-29
"""

from __future__ import annotations

from typing import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0005_active_learning_governance"
down_revision: str | None = "0004_prior_studies"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

json_document = sa.JSON().with_variant(
    postgresql.JSONB(astext_type=sa.Text()), "postgresql"
)

feedback_target_task = sa.Enum(
    "detector",
    "rbc_sickle",
    "rbc_oval",
    "wbc_leukemia",
    "wbc_formula",
    "platelet_adjudication",
    name="feedbacktargettask",
    native_enum=False,
    length=48,
)

model_candidate_status = sa.Enum(
    "registered",
    "independent_test_passed",
    "shadow_running",
    "shadow_passed",
    "release_approved",
    "rejected",
    name="modelcandidatestatus",
    native_enum=False,
    length=48,
)


def upgrade() -> None:
    # Nullable only for corrections created before this migration. New API
    # requests require a task; legacy rows cannot be accepted into a dataset.
    op.add_column(
        "feedback_labels",
        sa.Column("target_task", feedback_target_task, nullable=True),
    )

    op.create_table(
        "golden_dataset_versions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("organization_id", sa.Uuid(), nullable=False),
        sa.Column("dataset_id", sa.String(length=96), nullable=False),
        sa.Column("target_task", feedback_target_task, nullable=False),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("parent_version_pk", sa.Uuid(), nullable=True),
        sa.Column("ontology_version", sa.String(length=32), nullable=False),
        sa.Column("item_count", sa.Integer(), nullable=False),
        sa.Column("patient_group_count", sa.Integer(), nullable=False),
        sa.Column("split_counts", json_document, nullable=False),
        sa.Column("class_counts", json_document, nullable=False),
        sa.Column("data_use_basis", sa.String(length=64), nullable=False),
        sa.Column("license_reference", sa.String(length=512), nullable=False),
        sa.Column("deidentified_attested", sa.Boolean(), nullable=False),
        sa.Column("data_use_attested", sa.Boolean(), nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("manifest_sha256", sa.String(length=64), nullable=False),
        sa.Column("manifest_storage_key", sa.String(length=1024), nullable=False),
        sa.Column("manifest_json", json_document, nullable=False),
        sa.Column("created_by_user_id", sa.Uuid(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["organization_id"], ["organizations.id"], ondelete="RESTRICT"
        ),
        sa.ForeignKeyConstraint(
            ["parent_version_pk"],
            ["golden_dataset_versions.id"],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["created_by_user_id"], ["users.id"], ondelete="RESTRICT"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "organization_id",
            "target_task",
            "version_number",
            name="uq_golden_dataset_task_version",
        ),
        sa.UniqueConstraint(
            "organization_id",
            "dataset_id",
            name="uq_golden_dataset_org_id",
        ),
    )
    op.create_index(
        "ix_golden_dataset_org_task",
        "golden_dataset_versions",
        ["organization_id", "target_task"],
    )
    op.create_index(
        op.f("ix_golden_dataset_versions_organization_id"),
        "golden_dataset_versions",
        ["organization_id"],
    )
    op.create_index(
        op.f("ix_golden_dataset_versions_manifest_sha256"),
        "golden_dataset_versions",
        ["manifest_sha256"],
    )

    op.create_table(
        "golden_dataset_items",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("organization_id", sa.Uuid(), nullable=False),
        sa.Column("dataset_version_pk", sa.Uuid(), nullable=False),
        sa.Column("feedback_label_id", sa.Uuid(), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("split", sa.String(length=16), nullable=False),
        sa.Column("source_group_sha256", sa.String(length=64), nullable=False),
        sa.Column("corrected_class", sa.String(length=64), nullable=False),
        sa.Column("crop_sha256", sa.String(length=64), nullable=False),
        sa.Column("pixel_tensor_sha256", sa.String(length=64), nullable=False),
        sa.Column("crop_storage_key", sa.String(length=1024), nullable=False),
        sa.Column("snapshot", json_document, nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["organization_id"], ["organizations.id"], ondelete="RESTRICT"
        ),
        sa.ForeignKeyConstraint(
            ["dataset_version_pk"],
            ["golden_dataset_versions.id"],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["feedback_label_id"], ["feedback_labels.id"], ondelete="RESTRICT"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "dataset_version_pk",
            "feedback_label_id",
            name="uq_golden_dataset_version_feedback",
        ),
        sa.UniqueConstraint(
            "dataset_version_pk",
            "ordinal",
            name="uq_golden_dataset_version_ordinal",
        ),
    )
    op.create_index(
        "ix_golden_dataset_split_group",
        "golden_dataset_items",
        ["dataset_version_pk", "split", "source_group_sha256"],
    )
    op.create_index(
        op.f("ix_golden_dataset_items_organization_id"),
        "golden_dataset_items",
        ["organization_id"],
    )
    op.create_index(
        op.f("ix_golden_dataset_items_dataset_version_pk"),
        "golden_dataset_items",
        ["dataset_version_pk"],
    )
    op.create_index(
        op.f("ix_golden_dataset_items_feedback_label_id"),
        "golden_dataset_items",
        ["feedback_label_id"],
    )

    op.create_table(
        "model_candidates",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("organization_id", sa.Uuid(), nullable=False),
        sa.Column("candidate_id", sa.String(length=96), nullable=False),
        sa.Column("model_id", sa.String(length=128), nullable=False),
        sa.Column("base_model_version", sa.String(length=64), nullable=False),
        sa.Column("base_checkpoint_sha256", sa.String(length=64), nullable=False),
        sa.Column("base_registry_sha256", sa.String(length=64), nullable=False),
        sa.Column("candidate_version", sa.String(length=64), nullable=False),
        sa.Column("framework", sa.String(length=64), nullable=False),
        sa.Column("stack", sa.String(length=32), nullable=False),
        sa.Column("dataset_version_pk", sa.Uuid(), nullable=False),
        sa.Column("checkpoint_sha256", sa.String(length=64), nullable=False),
        sa.Column("training_config_sha256", sa.String(length=64), nullable=False),
        sa.Column("locked_test_set_sha256", sa.String(length=64), nullable=False),
        sa.Column("training_metrics", json_document, nullable=False),
        sa.Column("independent_test_metrics", json_document, nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("status", model_candidate_status, nullable=False),
        sa.Column("created_by_user_id", sa.Uuid(), nullable=False),
        sa.Column("status_updated_by_user_id", sa.Uuid(), nullable=False),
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
        sa.ForeignKeyConstraint(
            ["dataset_version_pk"],
            ["golden_dataset_versions.id"],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["created_by_user_id"], ["users.id"], ondelete="RESTRICT"
        ),
        sa.ForeignKeyConstraint(
            ["status_updated_by_user_id"], ["users.id"], ondelete="RESTRICT"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "organization_id",
            "candidate_id",
            name="uq_model_candidate_org_id",
        ),
        sa.UniqueConstraint(
            "organization_id",
            "model_id",
            "candidate_version",
            name="uq_model_candidate_version",
        ),
    )
    op.create_index(
        "ix_model_candidate_org_status",
        "model_candidates",
        ["organization_id", "status"],
    )
    op.create_index(
        op.f("ix_model_candidates_organization_id"),
        "model_candidates",
        ["organization_id"],
    )
    op.create_index(
        op.f("ix_model_candidates_dataset_version_pk"),
        "model_candidates",
        ["dataset_version_pk"],
    )

    op.create_table(
        "model_candidate_events",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("organization_id", sa.Uuid(), nullable=False),
        sa.Column("candidate_pk", sa.Uuid(), nullable=False),
        sa.Column("from_status", model_candidate_status, nullable=True),
        sa.Column("to_status", model_candidate_status, nullable=False),
        sa.Column("evidence", json_document, nullable=False),
        sa.Column("note", sa.Text(), nullable=False),
        sa.Column("actor_user_id", sa.Uuid(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["organization_id"], ["organizations.id"], ondelete="RESTRICT"
        ),
        sa.ForeignKeyConstraint(
            ["candidate_pk"], ["model_candidates.id"], ondelete="RESTRICT"
        ),
        sa.ForeignKeyConstraint(
            ["actor_user_id"], ["users.id"], ondelete="RESTRICT"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_model_candidate_event_created",
        "model_candidate_events",
        ["candidate_pk", "created_at"],
    )
    op.create_index(
        op.f("ix_model_candidate_events_organization_id"),
        "model_candidate_events",
        ["organization_id"],
    )
    op.create_index(
        op.f("ix_model_candidate_events_candidate_pk"),
        "model_candidate_events",
        ["candidate_pk"],
    )


def downgrade() -> None:
    op.drop_index(
        op.f("ix_model_candidate_events_candidate_pk"),
        table_name="model_candidate_events",
    )
    op.drop_index(
        op.f("ix_model_candidate_events_organization_id"),
        table_name="model_candidate_events",
    )
    op.drop_index(
        "ix_model_candidate_event_created", table_name="model_candidate_events"
    )
    op.drop_table("model_candidate_events")

    op.drop_index(
        op.f("ix_model_candidates_dataset_version_pk"),
        table_name="model_candidates",
    )
    op.drop_index(
        op.f("ix_model_candidates_organization_id"), table_name="model_candidates"
    )
    op.drop_index("ix_model_candidate_org_status", table_name="model_candidates")
    op.drop_table("model_candidates")

    op.drop_index(
        op.f("ix_golden_dataset_items_feedback_label_id"),
        table_name="golden_dataset_items",
    )
    op.drop_index(
        op.f("ix_golden_dataset_items_dataset_version_pk"),
        table_name="golden_dataset_items",
    )
    op.drop_index(
        op.f("ix_golden_dataset_items_organization_id"),
        table_name="golden_dataset_items",
    )
    op.drop_index(
        "ix_golden_dataset_split_group", table_name="golden_dataset_items"
    )
    op.drop_table("golden_dataset_items")

    op.drop_index(
        op.f("ix_golden_dataset_versions_manifest_sha256"),
        table_name="golden_dataset_versions",
    )
    op.drop_index(
        op.f("ix_golden_dataset_versions_organization_id"),
        table_name="golden_dataset_versions",
    )
    op.drop_index(
        "ix_golden_dataset_org_task", table_name="golden_dataset_versions"
    )
    op.drop_table("golden_dataset_versions")
    op.drop_column("feedback_labels", "target_task")
