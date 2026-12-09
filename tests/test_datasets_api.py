"""Integration tests for /api/v1/datasets REST endpoints."""

from pathlib import Path
import time
from uuid import UUID, uuid4

from fastapi import status
from fastapi.testclient import TestClient

from backend.core.config import Settings
from backend.main import create_app


def _sample_csv(rows: int = 12) -> bytes:
    lines = ["id,score,segment"]
    for idx in range(rows):
        segment = "enterprise" if idx % 2 == 0 else "growth"
        lines.append(f"{idx},{10.0 + idx},{segment}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def test_upload_list_detail_preview_profile_and_delete_flow(client: TestClient) -> None:
    # 1. Upload
    upload_resp = client.post(
        "/api/v1/datasets",
        files={"file": ("customers.csv", _sample_csv(rows=12), "text/csv")},
    )
    assert upload_resp.status_code == status.HTTP_201_CREATED
    created = upload_resp.json()
    UUID(created["dataset_id"])
    assert created["original_filename"] == "customers.csv"
    assert created["size_bytes"] > 0
    assert "stored_filename" not in created

    dataset_id = created["dataset_id"]

    # 2. List
    list_resp = client.get("/api/v1/datasets")
    assert list_resp.status_code == status.HTTP_200_OK
    listed = list_resp.json()
    assert listed["total"] == 1
    assert listed["datasets"][0]["dataset_id"] == dataset_id

    # 3. Detail
    detail_resp = client.get(f"/api/v1/datasets/{dataset_id}")
    assert detail_resp.status_code == status.HTTP_200_OK
    assert detail_resp.json() == created

    # 4. Preview (10 rows max out of 12)
    preview_resp = client.get(f"/api/v1/datasets/{dataset_id}/preview")
    assert preview_resp.status_code == status.HTTP_200_OK
    preview = preview_resp.json()
    assert preview["columns"] == ["id", "score", "segment"]
    assert preview["returned_rows"] == 10
    assert preview["total_rows"] == 12
    assert len(preview["rows"]) == 10

    # 5. Profile
    profile_resp = client.get(f"/api/v1/datasets/{dataset_id}/profile")
    assert profile_resp.status_code == status.HTTP_200_OK
    profile = profile_resp.json()
    assert profile["row_count"] == 12
    assert profile["column_count"] == 3
    assert profile["duplicate_row_count"] == 0
    assert profile["missing_overview"]["total_missing_cells"] == 0
    assert len(profile["columns"]) == 3

    score_col = next(c for c in profile["columns"] if c["name"] == "score")
    assert score_col["logical_type"] == "numeric"
    assert score_col["numeric_stats"]["min"] == 10.0
    assert score_col["numeric_stats"]["max"] == 21.0
    assert score_col["chart"]["chart_type"] == "histogram"

    # 6. Delete
    delete_resp = client.delete(f"/api/v1/datasets/{dataset_id}")
    assert delete_resp.status_code == status.HTTP_200_OK
    assert delete_resp.json() == {"status": "deleted", "dataset_id": dataset_id}

    assert client.get(f"/api/v1/datasets/{dataset_id}").status_code == status.HTTP_404_NOT_FOUND
    assert client.get("/api/v1/datasets").json()["total"] == 0


def test_list_datasets_orders_newest_first(client: TestClient) -> None:
    first = client.post(
        "/api/v1/datasets",
        files={"file": ("first.csv", b"a\n1\n", "text/csv")},
    ).json()
    time.sleep(0.02)
    second = client.post(
        "/api/v1/datasets",
        files={"file": ("second.csv", b"a\n2\n", "text/csv")},
    ).json()

    listed = client.get("/api/v1/datasets").json()
    assert listed["total"] == 2
    assert [d["dataset_id"] for d in listed["datasets"]] == [
        second["dataset_id"],
        first["dataset_id"],
    ]


def test_invalid_dataset_id_and_missing_dataset_errors(client: TestClient) -> None:
    for bad_id in ("not-a-uuid", "..secret", "12345"):
        for suffix in ("", "/preview", "/profile"):
            resp = client.get(f"/api/v1/datasets/{bad_id}{suffix}")
            assert resp.status_code == status.HTTP_400_BAD_REQUEST
            assert resp.json()["error"]["code"] == "INVALID_DATASET_ID"

        del_resp = client.delete(f"/api/v1/datasets/{bad_id}")
        assert del_resp.status_code == status.HTTP_400_BAD_REQUEST

    # Encoded slash traversal never resolves to a dataset route.
    assert client.get("/api/v1/datasets/..%2Fetc%2Fpasswd").status_code == status.HTTP_404_NOT_FOUND

    missing_id = str(uuid4())
    for suffix in ("", "/preview", "/profile"):
        resp = client.get(f"/api/v1/datasets/{missing_id}{suffix}")
        assert resp.status_code == status.HTTP_404_NOT_FOUND
        assert resp.json()["error"]["code"] == "DATASET_NOT_FOUND"

    del_missing = client.delete(f"/api/v1/datasets/{missing_id}")
    assert del_missing.status_code == status.HTTP_404_NOT_FOUND
    assert del_missing.json()["error"]["code"] == "DATASET_NOT_FOUND"


def test_rejects_invalid_extension_and_malformed_csv_with_rollback(
    client: TestClient,
) -> None:
    bad_ext = client.post(
        "/api/v1/datasets",
        files={"file": ("notes.txt", b"a,b\n1,2\n", "text/plain")},
    )
    assert bad_ext.status_code == status.HTTP_400_BAD_REQUEST
    assert bad_ext.json()["error"]["code"] == "INVALID_FILE_TYPE"

    malformed = client.post(
        "/api/v1/datasets",
        files={"file": ("broken.csv", b'a,b\n1,2\n3,4,5,6\n"unclosed', "text/csv")},
    )
    assert malformed.status_code == status.HTTP_400_BAD_REQUEST
    assert malformed.json()["error"]["code"] == "INVALID_CSV_FILE"

    # Failed validation must roll back stored files so nothing remains listed.
    assert client.get("/api/v1/datasets").json()["total"] == 0


def test_rejects_oversized_upload_and_profiling_limits(tmp_path: Path) -> None:
    bounded_settings = Settings(
        environment="test",
        log_level="WARNING",
        data_dir=str(tmp_path / "data"),
        max_upload_size_mb=1,
        max_profile_rows=100,
        max_profile_columns=3,
    )
    with TestClient(create_app(settings=bounded_settings)) as bounded_client:
        oversized = b"a,b\n" + (b"12345,67890\n" * 100_000)  # > 1 MB
        too_big = bounded_client.post(
            "/api/v1/datasets",
            files={"file": ("huge.csv", oversized, "text/csv")},
        )
        assert too_big.status_code == status.HTTP_413_CONTENT_TOO_LARGE
        assert too_big.json()["error"]["code"] == "FILE_TOO_LARGE"

        too_wide = bounded_client.post(
            "/api/v1/datasets",
            files={"file": ("wide.csv", b"c1,c2,c3,c4\n1,2,3,4\n", "text/csv")},
        )
        assert too_wide.status_code == status.HTTP_400_BAD_REQUEST
        assert too_wide.json()["error"]["code"] == "COLUMN_LIMIT_EXCEEDED"

        too_tall = bounded_client.post(
            "/api/v1/datasets",
            files={"file": ("tall.csv", _sample_csv(rows=101), "text/csv")},
        )
        assert too_tall.status_code == status.HTTP_400_BAD_REQUEST
        assert too_tall.json()["error"]["code"] == "ROW_LIMIT_EXCEEDED"

        assert bounded_client.get("/api/v1/datasets").json()["total"] == 0


def test_uploaded_files_are_not_served_via_public_static_urls(
    client: TestClient,
) -> None:
    upload_resp = client.post(
        "/api/v1/datasets",
        files={"file": ("private.csv", b"a\n1\n", "text/csv")},
    )
    dataset_id = upload_resp.json()["dataset_id"]

    for path in (
        f"/uploads/{dataset_id}.csv",
        f"/data/uploads/{dataset_id}.csv",
        f"/backend/data/uploads/{dataset_id}.csv",
        f"/api/v1/uploads/{dataset_id}.csv",
    ):
        assert client.get(path).status_code == status.HTTP_404_NOT_FOUND
