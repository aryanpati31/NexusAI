"""Secure local file storage for uploaded datasets and metadata sidecars."""

from datetime import datetime, timezone
import hashlib
import logging
import os
from pathlib import Path
import re
from typing import BinaryIO
from uuid import UUID, uuid4

from fastapi import status
from pydantic import BaseModel, Field

from backend.core.exceptions import NexusAIError

logger = logging.getLogger("nexusai.storage")

_CHUNK_SIZE_BYTES = 64 * 1024
_MAX_DISPLAY_FILENAME_LEN = 120
_SAFE_FILENAME_CHARS_RE = re.compile(r"[^A-Za-z0-9._ -]+")


class StoredDatasetMetadata(BaseModel):
    """Metadata persisted alongside each uploaded dataset file."""

    dataset_id: str
    original_filename: str
    stored_filename: str
    size_bytes: int = Field(ge=1)
    sha256: str
    created_at_utc: datetime


class LocalDatasetStore:
    """Manages UUID-keyed dataset files within a sandboxed local directory."""

    def __init__(
        self,
        uploads_dir: Path,
        max_upload_size_bytes: int = 25 * 1024 * 1024,
        allowed_extensions: tuple[str, ...] = (".csv",),
    ) -> None:
        self.uploads_dir = uploads_dir.resolve()
        self.max_upload_size_bytes = max_upload_size_bytes
        self.allowed_extensions = tuple(ext.lower() for ext in allowed_extensions)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

    def _validate_dataset_id(self, dataset_id: str) -> str:
        """Ensure dataset_id is a canonical UUIDv4/UUID string with no path characters."""
        try:
            parsed = UUID(dataset_id)
        except (ValueError, TypeError) as exc:
            raise NexusAIError(
                message="Invalid dataset identifier.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_DATASET_ID",
            ) from exc

        canonical = str(parsed)
        if canonical != dataset_id:
            raise NexusAIError(
                message="Invalid dataset identifier format.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_DATASET_ID",
            )
        return canonical

    def _sanitize_filename(self, filename: str | None) -> str:
        """Strip directory components/unsafe chars and validate file extension."""
        if not filename or not filename.strip():
            raise NexusAIError(
                message="Uploaded file must include a filename.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_FILENAME",
            )

        # Normalize Windows/POSIX separators before taking basename to stop traversal.
        normalized = filename.replace("\\", "/")
        base_name = Path(normalized).name.strip()
        cleaned = _SAFE_FILENAME_CHARS_RE.sub("_", base_name).strip(". ")
        if not cleaned:
            raise NexusAIError(
                message="Uploaded filename contains no valid characters.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_FILENAME",
            )

        suffix = Path(cleaned).suffix.lower()
        if suffix not in self.allowed_extensions:
            allowed = ", ".join(self.allowed_extensions)
            raise NexusAIError(
                message=f"Unsupported file type '{suffix or 'none'}'. Allowed: {allowed}.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_FILE_TYPE",
            )

        if len(cleaned) > _MAX_DISPLAY_FILENAME_LEN:
            stem = Path(cleaned).stem[: _MAX_DISPLAY_FILENAME_LEN - len(suffix)]
            cleaned = f"{stem}{suffix}"

        return cleaned

    def _resolve_safe_path(self, filename: str) -> Path:
        """Resolve a child filename and assert it remains inside uploads_dir."""
        candidate = (self.uploads_dir / filename).resolve()
        if not candidate.is_relative_to(self.uploads_dir):
            raise NexusAIError(
                message="Resolved path escapes configured storage directory.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_STORAGE_PATH",
            )
        return candidate

    def _csv_path(self, dataset_id: str) -> Path:
        return self._resolve_safe_path(f"{dataset_id}.csv")

    def _meta_path(self, dataset_id: str) -> Path:
        return self._resolve_safe_path(f"{dataset_id}.meta.json")

    def save_upload(
        self, filename: str | None, stream: BinaryIO
    ) -> StoredDatasetMetadata:
        """Stream an uploaded CSV to disk while enforcing size and content guards."""
        safe_display_name = self._sanitize_filename(filename)
        dataset_id = str(uuid4())
        stored_filename = f"{dataset_id}.csv"

        final_csv_path = self._csv_path(dataset_id)
        temp_csv_path = self._resolve_safe_path(f"{dataset_id}.csv.tmp")
        final_meta_path = self._meta_path(dataset_id)
        temp_meta_path = self._resolve_safe_path(f"{dataset_id}.meta.json.tmp")

        total_bytes = 0
        digest = hashlib.sha256()

        try:
            with temp_csv_path.open("wb") as out_file:
                while True:
                    chunk = stream.read(_CHUNK_SIZE_BYTES)
                    if not chunk:
                        break

                    total_bytes += len(chunk)
                    if total_bytes > self.max_upload_size_bytes:
                        raise NexusAIError(
                            message=(
                                "Uploaded file exceeds the maximum allowed size of "
                                f"{self.max_upload_size_bytes} bytes."
                            ),
                            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                            error_code="FILE_TOO_LARGE",
                        )

                    if b"\x00" in chunk:
                        raise NexusAIError(
                            message="Uploaded file contains binary null bytes and is not valid CSV text.",
                            status_code=status.HTTP_400_BAD_REQUEST,
                            error_code="INVALID_CSV_CONTENT",
                        )

                    digest.update(chunk)
                    out_file.write(chunk)

            if total_bytes == 0:
                raise NexusAIError(
                    message="Uploaded file is empty.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="EMPTY_FILE",
                )

            metadata = StoredDatasetMetadata(
                dataset_id=dataset_id,
                original_filename=safe_display_name,
                stored_filename=stored_filename,
                size_bytes=total_bytes,
                sha256=digest.hexdigest(),
                created_at_utc=datetime.now(timezone.utc),
            )

            temp_meta_path.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
            os.replace(temp_csv_path, final_csv_path)
            os.replace(temp_meta_path, final_meta_path)

            logger.info(
                "Stored dataset %s (%s, %d bytes)",
                dataset_id,
                safe_display_name,
                total_bytes,
            )
            return metadata
        except Exception:
            for leftover in (temp_csv_path, temp_meta_path):
                if leftover.exists():
                    leftover.unlink(missing_ok=True)
            raise

    def get_metadata(self, dataset_id: str) -> StoredDatasetMetadata:
        """Load metadata for an existing dataset or raise 404."""
        canonical_id = self._validate_dataset_id(dataset_id)
        meta_path = self._meta_path(canonical_id)
        csv_path = self._csv_path(canonical_id)

        if not meta_path.is_file() or not csv_path.is_file():
            raise NexusAIError(
                message=f"Dataset '{canonical_id}' was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="DATASET_NOT_FOUND",
            )

        return StoredDatasetMetadata.model_validate_json(
            meta_path.read_text(encoding="utf-8")
        )

    def get_dataset_path(self, dataset_id: str) -> Path:
        """Return the verified local CSV path for an existing dataset."""
        canonical_id = self._validate_dataset_id(dataset_id)
        self.get_metadata(canonical_id)
        return self._csv_path(canonical_id)

    def list_datasets(self) -> list[StoredDatasetMetadata]:
        """List all valid stored datasets ordered newest first."""
        datasets: list[StoredDatasetMetadata] = []
        for meta_file in self.uploads_dir.glob("*.meta.json"):
            dataset_id = meta_file.name.removesuffix(".meta.json")
            try:
                datasets.append(self.get_metadata(dataset_id))
            except Exception as exc:
                logger.warning("Skipping invalid metadata file %s: %s", meta_file.name, exc)

        datasets.sort(key=lambda item: (item.created_at_utc, item.dataset_id), reverse=True)
        return datasets

    def delete_dataset(self, dataset_id: str) -> None:
        """Delete both the dataset CSV file and its metadata sidecar."""
        canonical_id = self._validate_dataset_id(dataset_id)
        self.get_metadata(canonical_id)

        self._csv_path(canonical_id).unlink(missing_ok=True)
        self._meta_path(canonical_id).unlink(missing_ok=True)
        logger.info("Deleted dataset %s", canonical_id)

