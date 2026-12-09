"""REST endpoints for dataset upload, listing, preview, profiling, and deletion."""

from fastapi import APIRouter, Depends, File, UploadFile, status

from backend.core.config import Settings, get_settings
from backend.schemas.dataset import (
    DatasetListResponse,
    DatasetPreviewResponse,
    DatasetProfileResponse,
    DatasetSummary,
)
from backend.services.data_intelligence import DataIntelligenceService
from backend.storage.file_store import LocalDatasetStore, StoredDatasetMetadata

router = APIRouter(prefix="/datasets", tags=["Datasets"])


def get_dataset_store(
    settings: Settings = Depends(get_settings),
) -> LocalDatasetStore:
    """Build a LocalDatasetStore configured from active application settings."""
    return LocalDatasetStore(
        uploads_dir=settings.uploads_dir,
        max_upload_size_bytes=settings.max_upload_size_bytes,
        allowed_extensions=settings.allowed_upload_extensions,
    )


def get_data_intelligence_service(
    settings: Settings = Depends(get_settings),
) -> DataIntelligenceService:
    """Build a DataIntelligenceService configured with profiling bounds."""
    return DataIntelligenceService(
        preview_row_limit=settings.preview_row_limit,
        max_profile_rows=settings.max_profile_rows,
        max_profile_columns=settings.max_profile_columns,
    )


def _to_summary(metadata: StoredDatasetMetadata) -> DatasetSummary:
    """Project internal storage metadata to the public DatasetSummary schema."""
    return DatasetSummary(
        dataset_id=metadata.dataset_id,
        original_filename=metadata.original_filename,
        size_bytes=metadata.size_bytes,
        created_at_utc=metadata.created_at_utc,
    )


@router.post(
    "",
    response_model=DatasetSummary,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a CSV dataset",
)
def upload_dataset(
    file: UploadFile = File(...),
    store: LocalDatasetStore = Depends(get_dataset_store),
    service: DataIntelligenceService = Depends(get_data_intelligence_service),
) -> DatasetSummary:
    """Store and validate an uploaded CSV file, rolling back on invalid CSV content."""
    try:
        metadata = store.save_upload(file.filename, file.file)
    finally:
        file.file.close()

    try:
        csv_path = store.get_dataset_path(metadata.dataset_id)
        service.validate_csv(csv_path)
    except Exception:
        store.delete_dataset(metadata.dataset_id)
        raise

    return _to_summary(metadata)


@router.get(
    "",
    response_model=DatasetListResponse,
    summary="List uploaded datasets",
)
def list_datasets(
    store: LocalDatasetStore = Depends(get_dataset_store),
) -> DatasetListResponse:
    """Return all uploaded datasets sorted newest first."""
    items = [_to_summary(meta) for meta in store.list_datasets()]
    return DatasetListResponse(datasets=items, total=len(items))


@router.get(
    "/{dataset_id}",
    response_model=DatasetSummary,
    summary="Retrieve dataset details",
)
def get_dataset(
    dataset_id: str,
    store: LocalDatasetStore = Depends(get_dataset_store),
) -> DatasetSummary:
    """Return metadata for a single dataset by ID."""
    return _to_summary(store.get_metadata(dataset_id))


@router.get(
    "/{dataset_id}/preview",
    response_model=DatasetPreviewResponse,
    summary="Preview first 10 rows of a dataset",
)
def preview_dataset(
    dataset_id: str,
    store: LocalDatasetStore = Depends(get_dataset_store),
    service: DataIntelligenceService = Depends(get_data_intelligence_service),
) -> DatasetPreviewResponse:
    """Return column headers and up to the configured preview row limit."""
    metadata = store.get_metadata(dataset_id)
    csv_path = store.get_dataset_path(dataset_id)
    return service.get_preview(metadata, csv_path)


@router.get(
    "/{dataset_id}/profile",
    response_model=DatasetProfileResponse,
    summary="Profile dataset schema, statistics, and charts",
)
def profile_dataset(
    dataset_id: str,
    store: LocalDatasetStore = Depends(get_dataset_store),
    service: DataIntelligenceService = Depends(get_data_intelligence_service),
) -> DatasetProfileResponse:
    """Run full Data Intelligence profiling on a stored CSV dataset."""
    metadata = store.get_metadata(dataset_id)
    csv_path = store.get_dataset_path(dataset_id)
    return service.profile_dataset(metadata, csv_path)


@router.delete(
    "/{dataset_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete an uploaded dataset",
)
def delete_dataset(
    dataset_id: str,
    store: LocalDatasetStore = Depends(get_dataset_store),
) -> dict[str, str]:
    """Delete a stored dataset CSV and its metadata sidecar."""
    store.delete_dataset(dataset_id)
    return {"status": "deleted", "dataset_id": dataset_id}

