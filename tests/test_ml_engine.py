"""Unit tests for ML schemas, catalog, inspection, training, comparison, and inference."""

import io
import json
from pathlib import Path

from fastapi import status
from pydantic import ValidationError
import pytest

from backend.core.exceptions import NexusAIError
from backend.schemas.ml import PreprocessingConfig, TargetInspectRequest
from backend.services.data_intelligence import DataIntelligenceService
from backend.services.ml_engine import MLEngineService
from backend.storage import LocalDatasetStore, LocalModelStore, StoredDatasetMetadata


@pytest.fixture
def dataset_store(tmp_path: Path) -> LocalDatasetStore:
    """Provide an isolated LocalDatasetStore backed by pytest tmp_path."""
    return LocalDatasetStore(uploads_dir=tmp_path / "uploads")


@pytest.fixture
def model_store(tmp_path: Path) -> LocalModelStore:
    """Provide an isolated LocalModelStore backed by pytest tmp_path."""
    return LocalModelStore(models_dir=tmp_path / "models")


@pytest.fixture
def ml_engine(model_store: LocalModelStore) -> MLEngineService:
    """Provide an MLEngineService configured for deterministic unit testing."""
    data_service = DataIntelligenceService(
        preview_row_limit=10,
        max_profile_rows=100,
        max_profile_columns=25,
    )
    return MLEngineService(
        data_service=data_service,
        model_store=model_store,
        max_train_rows=50,
        max_ohe_categories=10,
    )


def _save_csv(
    store: LocalDatasetStore, filename: str, content: str
) -> tuple[StoredDatasetMetadata, Path]:
    meta = store.save_upload(filename, io.BytesIO(content.encode("utf-8")))
    return meta, store.get_dataset_path(meta.dataset_id)


def test_algorithm_catalog_contains_all_seven_supported_algorithms(
    ml_engine: MLEngineService,
) -> None:
    catalog = ml_engine.get_algorithm_catalog()

    cls_ids = {algo.id for algo in catalog.classification}
    reg_ids = {algo.id for algo in catalog.regression}

    assert cls_ids == {
        "logistic_regression",
        "decision_tree_classifier",
        "random_forest_classifier",
        "knn_classifier",
    }
    assert reg_ids == {
        "linear_regression",
        "decision_tree_regressor",
        "random_forest_regressor",
    }

    knn = next(a for a in catalog.classification if a.id == "knn_classifier")
    assert knn.supports_feature_importance is False
    rf = next(a for a in catalog.classification if a.id == "random_forest_classifier")
    assert rf.supports_feature_importance is True


def test_inspect_target_categorical_classification_and_feature_schemas(
    dataset_store: LocalDatasetStore, ml_engine: MLEngineService
) -> None:
    rows = ["age,city,subscribed,churn"]
    for i in range(12):
        age = "" if i == 0 else str(20 + i)
        city = "NYC" if i % 2 == 0 else "LA"
        subscribed = "true" if i % 3 == 0 else "false"
        churn = "yes" if i % 2 == 0 else "no"
        rows.append(f"{age},{city},{subscribed},{churn}")

    meta, path = _save_csv(dataset_store, "churn.csv", "\n".join(rows) + "\n")
    result = ml_engine.inspect_target(meta, path, target_column="churn")

    assert result.suggested_task_type == "classification"
    assert result.effective_task_type == "classification"
    assert result.is_manual_override is False
    assert result.is_ambiguous is False
    assert result.usable_rows == 12
    assert result.class_labels == ["no", "yes"]

    by_name = {f.name: f for f in result.features}
    assert by_name["age"].logical_type == "numeric"
    assert by_name["age"].missing_count == 1
    assert by_name["age"].min_value == pytest.approx(21.0)
    assert by_name["age"].max_value == pytest.approx(31.0)
    assert by_name["city"].logical_type == "categorical"
    assert set(by_name["city"].categories) == {"NYC", "LA"}
    assert by_name["subscribed"].logical_type == "boolean"


def test_inspect_target_continuous_numeric_suggests_regression(
    dataset_store: LocalDatasetStore, ml_engine: MLEngineService
) -> None:
    rows = ["sqft,rooms,price"] + [
        f"{900 + i * 75},{2 + (i % 3)},{150000.5 + i * 12500.25}"
        for i in range(15)
    ]
    meta, path = _save_csv(dataset_store, "housing.csv", "\n".join(rows) + "\n")
    result = ml_engine.inspect_target(meta, path, target_column="price")

    assert result.suggested_task_type == "regression"
    assert result.effective_task_type == "regression"
    assert result.is_ambiguous is False
    assert result.class_labels == []


def test_inspect_target_flags_ambiguous_numeric_and_supports_override(
    dataset_store: LocalDatasetStore, ml_engine: MLEngineService
) -> None:
    # Low-cardinality integer target (0/1/2) -> ambiguous classification suggestion
    rows = ["x1,x2,rating"] + [f"{i},{i * 2},{i % 3}" for i in range(15)]
    meta, path = _save_csv(dataset_store, "ratings.csv", "\n".join(rows) + "\n")

    auto_res = ml_engine.inspect_target(meta, path, target_column="rating")
    assert auto_res.suggested_task_type == "classification"
    assert auto_res.effective_task_type == "classification"
    assert auto_res.is_ambiguous is True
    assert "override" in auto_res.detection_reason.lower()

    override_res = ml_engine.inspect_target(
        meta, path, target_column="rating", task_type_override="regression"
    )
    assert override_res.suggested_task_type == "classification"
    assert override_res.effective_task_type == "regression"
    assert override_res.is_manual_override is True


def test_invalid_regression_override_on_categorical_target_raises_error(
    dataset_store: LocalDatasetStore, ml_engine: MLEngineService
) -> None:
    rows = ["x,label"] + [f"{i},{'a' if i % 2 == 0 else 'b'}" for i in range(12)]
    meta, path = _save_csv(dataset_store, "cat.csv", "\n".join(rows) + "\n")

    with pytest.raises(NexusAIError) as exc_info:
        ml_engine.inspect_target(
            meta, path, target_column="label", task_type_override="regression"
        )
    assert exc_info.value.status_code == status.HTTP_400_BAD_REQUEST
    assert exc_info.value.error_code == "TASK_OVERRIDE_INVALID"


def test_missing_target_and_insufficient_rows_and_classes(
    dataset_store: LocalDatasetStore, ml_engine: MLEngineService
) -> None:
    # Missing target column
    rows = ["a,b"] + [f"{i},{i}" for i in range(12)]
    meta, path = _save_csv(dataset_store, "cols.csv", "\n".join(rows) + "\n")
    with pytest.raises(NexusAIError) as missing_exc:
        ml_engine.inspect_target(meta, path, target_column="nonexistent")
    assert missing_exc.value.error_code == "TARGET_NOT_FOUND"

    # Insufficient usable rows after missing target values
    sparse_rows = ["a,y"] + [f"{i},1" for i in range(6)] + [f"{i}," for i in range(8)]
    sparse_meta, sparse_path = _save_csv(
        dataset_store, "sparse.csv", "\n".join(sparse_rows) + "\n"
    )
    with pytest.raises(NexusAIError) as rows_exc:
        ml_engine.inspect_target(sparse_meta, sparse_path, target_column="y")
    assert rows_exc.value.error_code == "INSUFFICIENT_ROWS"

    # Single-class classification target
    one_class_rows = ["a,label"] + [f"{i},only_class" for i in range(12)]
    oc_meta, oc_path = _save_csv(
        dataset_store, "one_class.csv", "\n".join(one_class_rows) + "\n"
    )
    with pytest.raises(NexusAIError) as cls_exc:
        ml_engine.inspect_target(oc_meta, oc_path, target_column="label")
    assert cls_exc.value.error_code == "INSUFFICIENT_CLASSES"


def test_handles_missing_target_rows_inf_and_datetime_warnings(
    dataset_store: LocalDatasetStore, ml_engine: MLEngineService
) -> None:
    rows = ["created_at,feature_num,target_val"]
    for i in range(12):
        target = "" if i == 0 else ("inf" if i == 1 else str(10.5 + i * 1.25))
        rows.append(f"2026-01-{10 + i:02d},{i * 3},{target}")

    meta, path = _save_csv(dataset_store, "dates_and_inf.csv", "\n".join(rows) + "\n")
    res = ml_engine.inspect_target(meta, path, target_column="target_val")

    assert res.usable_rows == 10
    assert res.missing_target_rows == 2
    assert res.unsupported_columns == ["created_at"]
    by_name = {f.name: f for f in res.features}
    assert by_name["created_at"].is_supported is False
    assert by_name["feature_num"].is_supported is True
    assert any("date/datetime" in w.lower() for w in res.warnings)
    assert any("infinite" in w.lower() for w in res.warnings)

    # Reject if ONLY datetime features exist
    only_dates = ["dt,y"] + [f"2026-01-{10 + i:02d},{i}" for i in range(12)]
    dt_meta, dt_path = _save_csv(dataset_store, "only_dates.csv", "\n".join(only_dates) + "\n")
    with pytest.raises(NexusAIError) as no_feat_exc:
        ml_engine.inspect_target(dt_meta, dt_path, target_column="y")
    assert no_feat_exc.value.error_code == "NO_USABLE_FEATURES"


def test_reuses_data_intelligence_load_dataframe_and_row_limits(
    dataset_store: LocalDatasetStore, ml_engine: MLEngineService
) -> None:
    too_many = ["x,y"] + [f"{i},{i * 2}" for i in range(55)]  # max_train_rows=50
    meta, path = _save_csv(dataset_store, "too_many.csv", "\n".join(too_many) + "\n")

    with pytest.raises(NexusAIError) as exc_info:
        ml_engine.inspect_target(meta, path, target_column="y")
    assert exc_info.value.status_code == status.HTTP_400_BAD_REQUEST
    assert exc_info.value.error_code == "ROW_LIMIT_EXCEEDED"

    # Direct reuse check on valid file
    valid_meta, valid_path = _save_csv(
        dataset_store, "ok.csv", "x,y\n1,2\n3,4\n"
    )
    df = ml_engine.data_service.load_dataframe(valid_path, max_rows=50)
    assert list(df.columns) == ["x", "y"]
    assert len(df) == 2


def test_ml_schemas_enforce_strict_validation() -> None:
    with pytest.raises(ValidationError):
        PreprocessingConfig(test_size=0.8)  # > 0.5

    with pytest.raises(ValidationError):
        PreprocessingConfig(unknown_option="bad")  # extra="forbid"

    with pytest.raises(ValidationError):
        TargetInspectRequest(dataset_id="123", target_column="")

    with pytest.raises(ValidationError):
        TargetInspectRequest(
            dataset_id="123", target_column="y", unexpected_field=True
        )


def _classification_dataset(
    dataset_store: LocalDatasetStore,
) -> tuple[StoredDatasetMetadata, Path]:
    rows = ["num_score,user_city,is_vip,outcome"]
    for i in range(30):
        num = "" if i in (2, 17) else str(10 + i * 2)
        city = "" if i == 5 else ("NYC" if i % 3 == 0 else ("LA" if i % 3 == 1 else "SF"))
        vip = "true" if i >= 15 else "false"
        outcome = "approved" if (i >= 15 and i % 4 != 0) or i >= 22 else "declined"
        rows.append(f"{num},{city},{vip},{outcome}")
    return _save_csv(dataset_store, "loans.csv", "\n".join(rows) + "\n")


def _regression_dataset(
    dataset_store: LocalDatasetStore,
) -> tuple[StoredDatasetMetadata, Path]:
    rows = ["area_sqft,neighborhood,garage,price"]
    for i in range(30):
        area = "" if i == 4 else str(800 + i * 50)
        hood = "north" if i % 2 == 0 else "south"
        garage = "true" if i % 3 == 0 else "false"
        price = 100_000.0 + (i * 4500.0) + (15_000.0 if hood == "north" else 0.0)
        rows.append(f"{area},{hood},{garage},{price:.2f}")
    return _save_csv(dataset_store, "homes.csv", "\n".join(rows) + "\n")


@pytest.mark.parametrize(
    ("algorithm", "expect_importance"),
    [
        ("logistic_regression", True),
        ("decision_tree_classifier", True),
        ("random_forest_classifier", True),
        ("knn_classifier", False),
    ],
)
def test_train_all_classification_algorithms_and_evaluate(
    dataset_store: LocalDatasetStore,
    ml_engine: MLEngineService,
    algorithm: str,
    expect_importance: bool,
) -> None:
    meta, path = _classification_dataset(dataset_store)
    detail = ml_engine.train_model(
        meta,
        path,
        target_column="outcome",
        algorithm=algorithm,  # type: ignore[arg-type]
    )

    assert detail.task_type == "classification"
    assert detail.classification_metrics is not None
    assert detail.regression_metrics is None
    assert 0.0 <= (detail.classification_metrics.accuracy or 0.0) <= 1.0
    assert 0.0 <= (detail.classification_metrics.f1_weighted or 0.0) <= 1.0
    assert detail.classification_metrics.class_labels == ["approved", "declined"]
    assert len(detail.classification_metrics.confusion_matrix) == 2

    if expect_importance:
        assert detail.feature_importance.available is True
        assert {item.feature for item in detail.feature_importance.items} == {
            "num_score",
            "user_city",
            "is_vip",
        }
    else:
        assert detail.feature_importance.available is False
        assert "nearest neighbors" in (detail.feature_importance.message or "").lower()

    # Valid JSON serialization check
    serialized = json.loads(detail.model_dump_json())
    assert serialized["model_id"] == detail.model_id


@pytest.mark.parametrize(
    "algorithm",
    [
        "linear_regression",
        "decision_tree_regressor",
        "random_forest_regressor",
    ],
)
def test_train_all_regression_algorithms_and_evaluate(
    dataset_store: LocalDatasetStore,
    ml_engine: MLEngineService,
    algorithm: str,
) -> None:
    meta, path = _regression_dataset(dataset_store)
    detail = ml_engine.train_model(
        meta,
        path,
        target_column="price",
        algorithm=algorithm,  # type: ignore[arg-type]
    )

    assert detail.task_type == "regression"
    assert detail.regression_metrics is not None
    assert detail.classification_metrics is None
    assert detail.regression_metrics.mae is not None and detail.regression_metrics.mae >= 0.0
    assert detail.regression_metrics.mse is not None and detail.regression_metrics.mse >= 0.0
    assert detail.regression_metrics.rmse is not None and detail.regression_metrics.rmse >= 0.0
    assert detail.regression_metrics.r2 is not None
    assert len(detail.regression_metrics.actual_vs_predicted) == detail.test_rows
    pt = detail.regression_metrics.actual_vs_predicted[0]
    assert pt.residual == pytest.approx(pt.actual - pt.predicted, abs=1e-4)

    assert detail.feature_importance.available is True
    assert {item.feature for item in detail.feature_importance.items} == {
        "area_sqft",
        "neighborhood",
        "garage",
    }

    serialized = json.loads(detail.model_dump_json())
    assert serialized["regression_metrics"]["r2"] == detail.regression_metrics.r2


def test_preprocessing_fitted_strictly_on_train_split_no_leakage(
    dataset_store: LocalDatasetStore,
    model_store: LocalModelStore,
    ml_engine: MLEngineService,
) -> None:
    # Extreme outlier in last few rows; check scaler mean matches X_train only.
    rows = ["val,target"] + [f"{i * 10},{'a' if i % 2 == 0 else 'b'}" for i in range(16)]
    rows.extend(["100000,a", "200000,b", "300000,a", "400000,b"])
    meta, path = _save_csv(dataset_store, "leakage_check.csv", "\n".join(rows) + "\n")

    prep = PreprocessingConfig(test_size=0.25, random_state=7, stratify=False)
    detail = ml_engine.train_model(
        meta,
        path,
        target_column="target",
        algorithm="logistic_regression",
        preprocessing=prep,
    )
    pipeline = model_store.load_artifact(detail.model_id)
    scaler = pipeline.named_steps["preprocessor"].named_transformers_["numeric"].named_steps["scaler"]

    df = ml_engine.data_service.load_dataframe(path)
    full_mean = float(df["val"].mean())
    assert float(scaler.mean_[0]) != pytest.approx(full_mean)


def test_rare_class_disables_stratification_with_warning(
    dataset_store: LocalDatasetStore, ml_engine: MLEngineService
) -> None:
    rows = ["x,label"] + [f"{i},{'a' if i < 10 else 'b'}" for i in range(19)] + ["99,rare"]
    meta, path = _save_csv(dataset_store, "rare.csv", "\n".join(rows) + "\n")

    detail = ml_engine.train_model(
        meta,
        path,
        target_column="label",
        algorithm="decision_tree_classifier",
        preprocessing=PreprocessingConfig(stratify=True, random_state=42),
    )
    assert any("stratified split skipped" in w.lower() for w in detail.warnings)


def test_rejects_invalid_hyperparameters_and_task_mismatch(
    dataset_store: LocalDatasetStore, ml_engine: MLEngineService
) -> None:
    meta, path = _classification_dataset(dataset_store)

    # Task/algorithm mismatch
    with pytest.raises(NexusAIError) as mismatch_exc:
        ml_engine.train_model(
            meta, path, target_column="outcome", algorithm="linear_regression"
        )
    assert mismatch_exc.value.error_code == "TASK_ALGORITHM_MISMATCH"

    # Unknown hyperparameter
    with pytest.raises(NexusAIError) as unknown_exc:
        ml_engine.train_model(
            meta,
            path,
            target_column="outcome",
            algorithm="logistic_regression",
            hyperparameters={"arbitrary_param": 123},
        )
    assert unknown_exc.value.error_code == "INVALID_HYPERPARAMETERS"

    # Out-of-bounds hyperparameter
    with pytest.raises(NexusAIError) as bounds_exc:
        ml_engine.train_model(
            meta,
            path,
            target_column="outcome",
            algorithm="random_forest_classifier",
            hyperparameters={"n_estimators": 999},
        )
    assert bounds_exc.value.error_code == "INVALID_HYPERPARAMETERS"

    # Bool passed as int
    with pytest.raises(NexusAIError) as bool_exc:
        ml_engine.train_model(
            meta,
            path,
            target_column="outcome",
            algorithm="decision_tree_classifier",
            hyperparameters={"max_depth": True},
        )
    assert bool_exc.value.error_code == "INVALID_HYPERPARAMETERS"

    # KNN n_neighbors > train split size
    with pytest.raises(NexusAIError) as knn_exc:
        ml_engine.train_model(
            meta,
            path,
            target_column="outcome",
            algorithm="knn_classifier",
            hyperparameters={"n_neighbors": 40},
        )
    assert knn_exc.value.error_code == "INVALID_HYPERPARAMETERS"


def test_model_comparison_validates_compatibility_and_ranks_models(
    dataset_store: LocalDatasetStore, ml_engine: MLEngineService
) -> None:
    meta, path = _classification_dataset(dataset_store)
    other_meta, other_path = _save_csv(
        dataset_store,
        "other.csv",
        "num_score,user_city,is_vip,outcome\n"
        + "\n".join(f"{i},NYC,true,{'approved' if i % 2 == 0 else 'declined'}" for i in range(20))
        + "\n",
    )

    split_a = PreprocessingConfig(test_size=0.2, random_state=42, stratify=True)
    m1 = ml_engine.train_model(
        meta, path, target_column="outcome", algorithm="logistic_regression", preprocessing=split_a
    )
    m2 = ml_engine.train_model(
        meta, path, target_column="outcome", algorithm="random_forest_classifier", preprocessing=split_a
    )

    comp = ml_engine.compare_models([m1.model_id, m2.model_id])
    assert comp.ranking_metric == "f1_weighted"
    assert len(comp.models) == 2
    assert comp.best_model_id in {m1.model_id, m2.model_id}

    # Incompatible split settings
    m_diff_split = ml_engine.train_model(
        meta,
        path,
        target_column="outcome",
        algorithm="knn_classifier",
        preprocessing=PreprocessingConfig(test_size=0.3, random_state=42),
    )
    with pytest.raises(NexusAIError) as split_exc:
        ml_engine.compare_models([m1.model_id, m_diff_split.model_id])
    assert split_exc.value.error_code == "INCOMPATIBLE_MODEL_COMPARISON"

    # Incompatible dataset fingerprint
    m_diff_ds = ml_engine.train_model(
        other_meta,
        other_path,
        target_column="outcome",
        algorithm="logistic_regression",
        preprocessing=split_a,
    )
    with pytest.raises(NexusAIError) as ds_exc:
        ml_engine.compare_models([m1.model_id, m_diff_ds.model_id])
    assert ds_exc.value.error_code == "INCOMPATIBLE_MODEL_COMPARISON"

    # Duplicate model ID rejected
    with pytest.raises(NexusAIError) as dup_exc:
        ml_engine.compare_models([m1.model_id, m1.model_id])
    assert dup_exc.value.error_code == "INVALID_COMPARISON_REQUEST"


@pytest.mark.parametrize("encoding", ["onehot", "ordinal"])
def test_inference_single_batch_unseen_categories_and_survives_csv_deletion(
    dataset_store: LocalDatasetStore,
    ml_engine: MLEngineService,
    encoding: str,
) -> None:
    meta, path = _classification_dataset(dataset_store)
    detail = ml_engine.train_model(
        meta,
        path,
        target_column="outcome",
        algorithm="random_forest_classifier",
        preprocessing=PreprocessingConfig(
            categorical_encoding=encoding,  # type: ignore[arg-type]
            categorical_imputation="constant",
            numeric_scaling="minmax",
        ),
    )

    # Delete source CSV; model inference must continue working without source file.
    dataset_store.delete_dataset(meta.dataset_id)

    # Single + batch with unseen category ('Austin') and missing numeric (None)
    pred_res = ml_engine.predict(
        detail.model_id,
        [
            {"num_score": 55, "user_city": "Austin", "is_vip": True},
            {"num_score": None, "user_city": None, "is_vip": False},
        ],
    )
    assert pred_res.prediction_count == 2
    for row in pred_res.results:
        assert row.prediction in {"approved", "declined"}
        assert row.probabilities is not None
        assert pytest.approx(sum(row.probabilities.values()), abs=1e-4) == 1.0

    # Valid JSON serialization
    assert json.loads(pred_res.model_dump_json())["prediction_count"] == 2


def test_inference_rejects_invalid_prediction_records(
    dataset_store: LocalDatasetStore, ml_engine: MLEngineService
) -> None:
    meta, path = _regression_dataset(dataset_store)
    detail = ml_engine.train_model(
        meta, path, target_column="price", algorithm="linear_regression"
    )

    # Missing required field
    with pytest.raises(NexusAIError) as missing_exc:
        ml_engine.predict(detail.model_id, [{"area_sqft": 1200, "neighborhood": "north"}])
    assert missing_exc.value.error_code == "INVALID_PREDICTION_INPUT"

    # Unexpected extra field
    with pytest.raises(NexusAIError) as extra_exc:
        ml_engine.predict(
            detail.model_id,
            [{"area_sqft": 1200, "neighborhood": "north", "garage": True, "extra": 1}],
        )
    assert extra_exc.value.error_code == "INVALID_PREDICTION_INPUT"

    # Invalid type / bool in numeric feature
    with pytest.raises(NexusAIError) as type_exc:
        ml_engine.predict(
            detail.model_id,
            [{"area_sqft": True, "neighborhood": "north", "garage": False}],
        )
    assert type_exc.value.error_code == "INVALID_PREDICTION_INPUT"

    # Non-finite NaN / Inf rejected
    with pytest.raises(NexusAIError) as inf_exc:
        ml_engine.predict(
            detail.model_id,
            [{"area_sqft": float("inf"), "neighborhood": "north", "garage": False}],
        )
    assert inf_exc.value.error_code == "INVALID_PREDICTION_INPUT"

