"""Isolated unit tests for LocalModelStore and ML storage configuration."""

import os
from pathlib import Path
import time
from uuid import UUID, uuid4

from fastapi import status
import numpy as np
from pydantic import ValidationError
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.core.config import Settings
from backend.core.exceptions import NexusAIError
from backend.storage import LocalModelStore


@pytest.fixture
def model_store(tmp_path: Path) -> LocalModelStore:
    """Provide a LocalModelStore backed by an isolated pytest tmp_path."""
    return LocalModelStore(models_dir=tmp_path / "models")


def _fit_sample_pipeline() -> Pipeline:
    X = np.array([[0.0, 1.0], [0.2, 0.8], [1.0, 0.0], [0.9, 0.1]])
    y = np.array([0, 0, 1, 1])
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression())])
    pipe.fit(X, y)
    return pipe


def test_settings_expose_ml_storage_and_training_limits(test_settings: Settings) -> None:
    assert test_settings.models_dir.name == "models"
    assert test_settings.max_train_rows == 50_000
    assert test_settings.max_ohe_categories == 50

    custom = Settings(max_train_rows=100_000, max_ohe_categories=25)
    assert custom.max_train_rows == 100_000
    assert custom.max_ohe_categories == 25

    with pytest.raises(ValidationError):
        Settings(max_train_rows=100_001)


def test_save_load_and_predict_valid_sklearn_pipeline(
    model_store: LocalModelStore,
) -> None:
    pipe = _fit_sample_pipeline()
    metadata = model_store.save_model(
        artifact=pipe,
        model_name="Baseline Logistic",
        dataset_id=str(uuid4()),
        dataset_filename="iris.csv",
        dataset_sha256="a" * 64,
        target_column="label",
        task_type="classification",
        algorithm="logistic_regression",
        details={"accuracy": 1.0},
    )

    UUID(metadata.model_id)
    assert metadata.model_name == "Baseline Logistic"
    assert metadata.artifact_filename == f"{metadata.model_id}.joblib"
    assert metadata.artifact_size_bytes > 0
    assert len(metadata.artifact_sha256) == 64
    assert (model_store.models_dir / f"{metadata.model_id}.joblib").is_file()
    assert (model_store.models_dir / f"{metadata.model_id}.meta.json").is_file()

    loaded_meta = model_store.get_metadata(metadata.model_id)
    assert loaded_meta == metadata

    loaded_pipe = model_store.load_artifact(metadata.model_id)
    preds = loaded_pipe.predict(np.array([[0.0, 1.0], [1.0, 0.0]]))
    assert list(preds) == [0, 1]


def test_save_model_sanitizes_name_and_rejects_empty_names(
    model_store: LocalModelStore,
) -> None:
    pipe = _fit_sample_pipeline()
    meta = model_store.save_model(
        artifact=pipe,
        model_name=r"..\..\evil$model*name",
        dataset_id=str(uuid4()),
        dataset_filename="data.csv",
        dataset_sha256="b" * 64,
        target_column="y",
        task_type="classification",
        algorithm="logistic_regression",
    )
    assert meta.model_name == "evil_model_name"

    for bad_name in ("", "   ", "///"):
        with pytest.raises(NexusAIError) as exc_info:
            model_store.save_model(
                artifact=pipe,
                model_name=bad_name,
                dataset_id=str(uuid4()),
                dataset_filename="data.csv",
                dataset_sha256="b" * 64,
                target_column="y",
                task_type="classification",
                algorithm="logistic_regression",
            )
        assert exc_info.value.status_code == status.HTTP_400_BAD_REQUEST
        assert exc_info.value.error_code == "INVALID_MODEL_NAME"


def test_failed_save_cleans_up_partial_and_temp_files(
    model_store: LocalModelStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Serialization failure (unpicklable object) leaves directory empty.
    with pytest.raises(Exception):
        model_store.save_model(
            artifact=lambda x: x,
            model_name="Unpicklable",
            dataset_id=str(uuid4()),
            dataset_filename="data.csv",
            dataset_sha256="c" * 64,
            target_column="y",
            task_type="regression",
            algorithm="linear_regression",
        )
    assert list(model_store.models_dir.iterdir()) == []

    # 2. Metadata replace failure cleans up already-moved artifact file.
    real_replace = os.replace
    call_count = 0

    def fail_on_meta_replace(src: Path, dst: Path) -> None:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise OSError("Simulated disk failure on metadata write")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_on_meta_replace)
    with pytest.raises(OSError):
        model_store.save_model(
            artifact=_fit_sample_pipeline(),
            model_name="Atomic Rollback Test",
            dataset_id=str(uuid4()),
            dataset_filename="data.csv",
            dataset_sha256="d" * 64,
            target_column="y",
            task_type="classification",
            algorithm="logistic_regression",
        )
    assert list(model_store.models_dir.iterdir()) == []


def test_incomplete_models_are_never_exposed(model_store: LocalModelStore) -> None:
    orphan_artifact_id = str(uuid4())
    (model_store.models_dir / f"{orphan_artifact_id}.joblib").write_bytes(b"partial")

    orphan_meta_id = str(uuid4())
    (model_store.models_dir / f"{orphan_meta_id}.meta.json").write_text("{}", encoding="utf-8")

    assert model_store.list_models() == []

    for incomplete_id in (orphan_artifact_id, orphan_meta_id):
        with pytest.raises(NexusAIError) as exc_info:
            model_store.get_metadata(incomplete_id)
        assert exc_info.value.status_code == status.HTTP_404_NOT_FOUND
        assert exc_info.value.error_code == "MODEL_NOT_FOUND"


def test_load_artifact_detects_sha256_tampering(model_store: LocalModelStore) -> None:
    meta = model_store.save_model(
        artifact=_fit_sample_pipeline(),
        model_name="Integrity Guard",
        dataset_id=str(uuid4()),
        dataset_filename="data.csv",
        dataset_sha256="e" * 64,
        target_column="y",
        task_type="classification",
        algorithm="logistic_regression",
    )

    artifact_path = model_store.models_dir / meta.artifact_filename
    artifact_path.write_bytes(b"corrupted-bytes")

    with pytest.raises(NexusAIError) as exc_info:
        model_store.load_artifact(meta.model_id)
    assert exc_info.value.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    assert exc_info.value.error_code == "MODEL_INTEGRITY_ERROR"


def test_list_and_delete_models_newest_first(model_store: LocalModelStore) -> None:
    pipe = _fit_sample_pipeline()
    first = model_store.save_model(
        artifact=pipe,
        model_name="First Model",
        dataset_id=str(uuid4()),
        dataset_filename="data.csv",
        dataset_sha256="f" * 64,
        target_column="y",
        task_type="classification",
        algorithm="logistic_regression",
    )
    time.sleep(0.02)
    second = model_store.save_model(
        artifact=pipe,
        model_name="Second Model",
        dataset_id=str(uuid4()),
        dataset_filename="data.csv",
        dataset_sha256="f" * 64,
        target_column="y",
        task_type="classification",
        algorithm="logistic_regression",
    )

    listed = model_store.list_models()
    assert [m.model_id for m in listed] == [second.model_id, first.model_id]

    model_store.delete_model(first.model_id)
    assert [m.model_id for m in model_store.list_models()] == [second.model_id]
    assert not (model_store.models_dir / first.artifact_filename).exists()
    assert not (model_store.models_dir / f"{first.model_id}.meta.json").exists()


def test_invalid_ids_missing_models_and_path_traversal_checks(
    model_store: LocalModelStore,
) -> None:
    for bad_id in ("not-a-uuid", "../escape", str(uuid4()).upper()):
        with pytest.raises(NexusAIError) as exc_info:
            model_store.get_metadata(bad_id)
        assert exc_info.value.status_code == status.HTTP_400_BAD_REQUEST
        assert exc_info.value.error_code == "INVALID_MODEL_ID"

    with pytest.raises(NexusAIError) as missing_exc:
        model_store.delete_model(str(uuid4()))
    assert missing_exc.value.status_code == status.HTTP_404_NOT_FOUND
    assert missing_exc.value.error_code == "MODEL_NOT_FOUND"

    with pytest.raises(NexusAIError) as traversal_exc:
        model_store._resolve_safe_path("../outside.joblib")
    assert traversal_exc.value.status_code == status.HTTP_400_BAD_REQUEST
    assert traversal_exc.value.error_code == "INVALID_STORAGE_PATH"

