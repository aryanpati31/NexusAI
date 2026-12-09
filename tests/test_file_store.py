"""Isolated unit tests for LocalDatasetStore and storage configuration."""

import io
from pathlib import Path
import time
from uuid import UUID, uuid4

from fastapi import status
import pytest

from backend.core.config import Settings
from backend.core.exceptions import NexusAIError
from backend.storage import LocalDatasetStore


@pytest.fixture
def store(tmp_path: Path) -> LocalDatasetStore:
    """Provide a LocalDatasetStore backed by an isolated pytest tmp_path."""
    return LocalDatasetStore(
        uploads_dir=tmp_path / "uploads",
        max_upload_size_bytes=1024,
        allowed_extensions=(".csv",),
    )


def test_settings_expose_storage_and_profiling_limits(test_settings: Settings) -> None:
    assert test_settings.preview_row_limit == 10
    assert test_settings.max_profile_rows == 100_000
    assert test_settings.max_profile_columns == 200
    assert test_settings.max_upload_size_bytes == 25 * 1024 * 1024
    assert test_settings.uploads_dir.name == "uploads"


def test_save_and_read_valid_csv_upload(store: LocalDatasetStore) -> None:
    payload = b"id,score\n1,95.5\n2,88.0\n"
    metadata = store.save_upload("sales_data.csv", io.BytesIO(payload))

    UUID(metadata.dataset_id)
    assert metadata.original_filename == "sales_data.csv"
    assert metadata.stored_filename == f"{metadata.dataset_id}.csv"
    assert metadata.size_bytes == len(payload)
    assert len(metadata.sha256) == 64

    csv_path = store.get_dataset_path(metadata.dataset_id)
    assert csv_path.is_file()
    assert csv_path.read_bytes() == payload
    assert csv_path.parent == store.uploads_dir

    loaded = store.get_metadata(metadata.dataset_id)
    assert loaded == metadata


def test_save_upload_sanitizes_path_traversal_filenames(store: LocalDatasetStore) -> None:
    payload = b"col\nval\n"
    metadata = store.save_upload(r"..\..\secret\evil$file.csv", io.BytesIO(payload))

    assert metadata.original_filename == "evil_file.csv"
    saved_path = store.get_dataset_path(metadata.dataset_id)
    assert saved_path.parent == store.uploads_dir


@pytest.mark.parametrize("bad_name", [None, "", "   ", "notes.txt", "data.json", "noext", ".csv"])
def test_save_upload_rejects_invalid_filenames(
    store: LocalDatasetStore, bad_name: str | None
) -> None:
    with pytest.raises(NexusAIError) as exc_info:
        store.save_upload(bad_name, io.BytesIO(b"a,b\n1,2\n"))

    assert exc_info.value.status_code == status.HTTP_400_BAD_REQUEST


def test_save_upload_enforces_max_size_and_cleans_up(store: LocalDatasetStore) -> None:
    oversized = b"a,b\n" + (b"1,2\n" * 400)  # > 1024 bytes

    with pytest.raises(NexusAIError) as exc_info:
        store.save_upload("big.csv", io.BytesIO(oversized))

    assert exc_info.value.status_code == status.HTTP_413_CONTENT_TOO_LARGE
    assert exc_info.value.error_code == "FILE_TOO_LARGE"
    assert list(store.uploads_dir.iterdir()) == []


def test_save_upload_rejects_empty_file(store: LocalDatasetStore) -> None:
    with pytest.raises(NexusAIError) as exc_info:
        store.save_upload("empty.csv", io.BytesIO(b""))

    assert exc_info.value.status_code == status.HTTP_400_BAD_REQUEST
    assert exc_info.value.error_code == "EMPTY_FILE"
    assert list(store.uploads_dir.iterdir()) == []


def test_save_upload_rejects_binary_null_bytes(store: LocalDatasetStore) -> None:
    with pytest.raises(NexusAIError) as exc_info:
        store.save_upload("binary.csv", io.BytesIO(b"col\n\x00\x01"))

    assert exc_info.value.status_code == status.HTTP_400_BAD_REQUEST
    assert exc_info.value.error_code == "INVALID_CSV_CONTENT"
    assert list(store.uploads_dir.iterdir()) == []


def test_list_and_delete_datasets(store: LocalDatasetStore) -> None:
    first = store.save_upload("first.csv", io.BytesIO(b"a\n1\n"))
    time.sleep(0.02)
    second = store.save_upload("second.csv", io.BytesIO(b"a\n2\n"))

    listed = store.list_datasets()
    assert [item.dataset_id for item in listed] == [second.dataset_id, first.dataset_id]

    store.delete_dataset(first.dataset_id)
    remaining = store.list_datasets()
    assert [item.dataset_id for item in remaining] == [second.dataset_id]

    with pytest.raises(NexusAIError) as exc_info:
        store.get_metadata(first.dataset_id)
    assert exc_info.value.status_code == status.HTTP_404_NOT_FOUND


def test_invalid_or_missing_dataset_id_raises_expected_errors(
    store: LocalDatasetStore,
) -> None:
    with pytest.raises(NexusAIError) as bad_id_exc:
        store.get_metadata("../not-a-uuid")
    assert bad_id_exc.value.status_code == status.HTTP_400_BAD_REQUEST
    assert bad_id_exc.value.error_code == "INVALID_DATASET_ID"

    with pytest.raises(NexusAIError) as missing_exc:
        store.get_metadata(str(uuid4()))
    assert missing_exc.value.status_code == status.HTTP_404_NOT_FOUND
    assert missing_exc.value.error_code == "DATASET_NOT_FOUND"

