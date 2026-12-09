"""Secure local file storage for trained ML pipeline artifacts and metadata sidecars."""

from datetime import datetime, timezone
import hashlib
import logging
import os
from pathlib import Path
import re
from typing import Any, Literal
from uuid import UUID, uuid4

from fastapi import status
import joblib
from pydantic import BaseModel, Field

from backend.core.exceptions import NexusAIError

logger = logging.getLogger("nexusai.storage.models")

_HASH_CHUNK_BYTES = 64 * 1024
_MAX_MODEL_NAME_LEN = 120
_SAFE_MODEL_NAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")


class StoredModelMetadata(BaseModel):
    """Metadata persisted alongside each serialized Scikit-learn pipeline artifact."""

    model_id: str
    model_name: str
    dataset_id: str
    dataset_filename: str
    dataset_sha256: str
    target_column: str
    task_type: Literal["classification", "regression"]
    algorithm: str
    artifact_filename: str
    artifact_size_bytes: int = Field(ge=1)
    artifact_sha256: str
    created_at_utc: datetime
    details: dict[str, Any] = Field(default_factory=dict)


def _compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest for a local file without loading it fully into RAM."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class LocalModelStore:
    """Manages UUID-keyed ML artifacts (.joblib) and metadata within a sandboxed directory."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir.resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def _validate_model_id(self, model_id: str) -> str:
        """Ensure model_id is a canonical UUID string with no path characters."""
        try:
            parsed = UUID(model_id)
        except (ValueError, TypeError) as exc:
            raise NexusAIError(
                message="Invalid model identifier.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_MODEL_ID",
            ) from exc

        canonical = str(parsed)
        if canonical != model_id:
            raise NexusAIError(
                message="Invalid model identifier format.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_MODEL_ID",
            )
        return canonical

    def _sanitize_model_name(self, model_name: str | None) -> str:
        """Normalize a user-provided model name and reject empty/unsafe inputs."""
        if not model_name or not model_name.strip():
            raise NexusAIError(
                message="Model name must not be empty.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_MODEL_NAME",
            )

        normalized = model_name.replace("\\", "/").split("/")[-1].strip()
        cleaned = _SAFE_MODEL_NAME_RE.sub("_", normalized).strip(". ")
        if not cleaned:
            raise NexusAIError(
                message="Model name contains no valid characters.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_MODEL_NAME",
            )

        return cleaned[:_MAX_MODEL_NAME_LEN]

    def _resolve_safe_path(self, filename: str) -> Path:
        """Resolve a child filename and assert it remains inside models_dir."""
        candidate = (self.models_dir / filename).resolve()
        if not candidate.is_relative_to(self.models_dir):
            raise NexusAIError(
                message="Resolved path escapes configured model storage directory.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_STORAGE_PATH",
            )
        return candidate

    def _artifact_path(self, model_id: str) -> Path:
        return self._resolve_safe_path(f"{model_id}.joblib")

    def _meta_path(self, model_id: str) -> Path:
        return self._resolve_safe_path(f"{model_id}.meta.json")

    def save_model(
        self,
        *,
        artifact: Any,
        model_name: str,
        dataset_id: str,
        dataset_filename: str,
        dataset_sha256: str,
        target_column: str,
        task_type: Literal["classification", "regression"],
        algorithm: str,
        details: dict[str, Any] | None = None,
    ) -> StoredModelMetadata:
        """Atomically persist a trained pipeline artifact first and metadata sidecar last."""
        safe_name = self._sanitize_model_name(model_name)
        model_id = str(uuid4())
        artifact_filename = f"{model_id}.joblib"

        final_artifact_path = self._artifact_path(model_id)
        temp_artifact_path = self._resolve_safe_path(f"{model_id}.joblib.tmp")
        final_meta_path = self._meta_path(model_id)
        temp_meta_path = self._resolve_safe_path(f"{model_id}.meta.json.tmp")

        try:
            joblib.dump(artifact, temp_artifact_path, compress=3)
            artifact_size_bytes = temp_artifact_path.stat().st_size
            if artifact_size_bytes <= 0:
                raise NexusAIError(
                    message="Serialized model artifact is empty.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    error_code="MODEL_SAVE_FAILED",
                )

            artifact_sha256 = _compute_file_sha256(temp_artifact_path)
            metadata = StoredModelMetadata(
                model_id=model_id,
                model_name=safe_name,
                dataset_id=dataset_id,
                dataset_filename=dataset_filename,
                dataset_sha256=dataset_sha256,
                target_column=target_column,
                task_type=task_type,
                algorithm=algorithm,
                artifact_filename=artifact_filename,
                artifact_size_bytes=artifact_size_bytes,
                artifact_sha256=artifact_sha256,
                created_at_utc=datetime.now(timezone.utc),
                details=details or {},
            )

            temp_meta_path.write_text(
                metadata.model_dump_json(indent=2), encoding="utf-8"
            )

            # Commit artifact first, then metadata last so incomplete models are never exposed.
            os.replace(temp_artifact_path, final_artifact_path)
            os.replace(temp_meta_path, final_meta_path)

            logger.info(
                "Stored ML model %s (%s, %s, %d bytes)",
                model_id,
                safe_name,
                algorithm,
                artifact_size_bytes,
            )
            return metadata
        except Exception:
            for leftover in (temp_artifact_path, temp_meta_path):
                if leftover.exists():
                    leftover.unlink(missing_ok=True)
            if final_artifact_path.exists() and not final_meta_path.exists():
                final_artifact_path.unlink(missing_ok=True)
            raise

    def get_metadata(self, model_id: str) -> StoredModelMetadata:
        """Load metadata for a complete saved model or raise 404."""
        canonical_id = self._validate_model_id(model_id)
        meta_path = self._meta_path(canonical_id)
        artifact_path = self._artifact_path(canonical_id)

        if not meta_path.is_file() or not artifact_path.is_file():
            raise NexusAIError(
                message=f"Model '{canonical_id}' was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="MODEL_NOT_FOUND",
            )

        return StoredModelMetadata.model_validate_json(
            meta_path.read_text(encoding="utf-8")
        )

    def load_artifact(self, model_id: str) -> Any:
        """Verify model existence and SHA-256 integrity before loading with joblib."""
        canonical_id = self._validate_model_id(model_id)
        metadata = self.get_metadata(canonical_id)
        artifact_path = self._artifact_path(canonical_id)

        actual_sha256 = _compute_file_sha256(artifact_path)
        if actual_sha256 != metadata.artifact_sha256:
            logger.error(
                "Checksum mismatch for model %s (expected %s, got %s)",
                canonical_id,
                metadata.artifact_sha256,
                actual_sha256,
            )
            raise NexusAIError(
                message=f"Model '{canonical_id}' failed integrity verification.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="MODEL_INTEGRITY_ERROR",
            )

        return joblib.load(artifact_path)

    def list_models(self) -> list[StoredModelMetadata]:
        """List all complete saved models ordered newest first."""
        models: list[StoredModelMetadata] = []
        for meta_file in self.models_dir.glob("*.meta.json"):
            model_id = meta_file.name.removesuffix(".meta.json")
            try:
                models.append(self.get_metadata(model_id))
            except Exception as exc:
                logger.warning("Skipping incomplete/invalid model metadata %s: %s", meta_file.name, exc)

        models.sort(key=lambda item: (item.created_at_utc, item.model_id), reverse=True)
        return models

    def delete_model(self, model_id: str) -> None:
        """Delete both the serialized model artifact and its metadata sidecar."""
        canonical_id = self._validate_model_id(model_id)
        self.get_metadata(canonical_id)

        self._artifact_path(canonical_id).unlink(missing_ok=True)
        self._meta_path(canonical_id).unlink(missing_ok=True)
        logger.info("Deleted ML model %s", canonical_id)

