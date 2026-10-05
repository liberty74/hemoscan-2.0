"""Legacy revision collisions must be visible before anyone migrates objects."""

from hemoscan_backend.db.models import Case, CaseBundleRevision
from hemoscan_backend.services.storage_inventory import inventory_storage_keys


def test_inventory_detects_legacy_revision_collisions_without_mutation(
    session_factory, completed_case
):
    case, analysis, revision = completed_case()
    source_key = f"cases/{case.case_id}/artifacts/input/source.png"
    bundle_key = f"cases/{case.case_id}/case_bundle.json"
    with session_factory() as db:
        stored_case = db.get(Case, case.id)
        stored_case.source_image_key = source_key
        first = db.get(CaseBundleRevision, revision.id)
        first.bundle_object_key = bundle_key
        db.add(CaseBundleRevision(
            organization_id=case.organization_id,
            case_pk=case.id,
            analysis_pk=analysis.id,
            revision=2,
            consensus_status=revision.consensus_status,
            bundle_content_sha256="b" * 64,
            previous_bundle_sha256=revision.bundle_content_sha256,
            bundle_local_path="/tmp/second/case_bundle.json",
            bundle_object_key=bundle_key,
            bundle_json={},
        ))
        db.commit()

        report = inventory_storage_keys(db)
        assert report["read_only"] is True
        assert report["object_bytes_verified"] is False
        assert report["migration_records"] == 3
        assert report["colliding_keys"] == 1
        assert report["collisions"][0]["current_key"] == bundle_key
        assert stored_case.source_image_key == source_key
        assert first.bundle_object_key == bundle_key
        assert not db.dirty
