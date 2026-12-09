"""REST endpoints for the Phase 2 Machine Learning Engine."""

from fastapi import APIRouter, Depends, status

from backend.api.v1.datasets import (
    get_data_intelligence_service,
    get_dataset_store,
)
from backend.core.config import Settings, get_settings
from backend.schemas.ml import (
    AlgorithmCatalogResponse,
    ModelCompareRequest,
    ModelCompareResponse,
    ModelListResponse,
    PredictRequest,
    PredictResponse,
    TargetInspectRequest,
    TargetInspectResponse,
    TrainedModelDetail,
    TrainModelRequest,
)
from backend.services.data_intelligence import DataIntelligenceService
from backend.services.ml_engine import MLEngineService
from backend.storage.file_store import LocalDatasetStore
from backend.storage.model_store import LocalModelStore

router = APIRouter(prefix="/ml", tags=["Machine Learning"])


def get_model_store(
    settings: Settings = Depends(get_settings),
) -> LocalModelStore:
    """Build a LocalModelStore configured from active application settings."""
    return LocalModelStore(models_dir=settings.models_dir)


def get_ml_engine_service(
    settings: Settings = Depends(get_settings),
    data_service: DataIntelligenceService = Depends(get_data_intelligence_service),
    model_store: LocalModelStore = Depends(get_model_store),
) -> MLEngineService:
    """Build an MLEngineService wired to shared data and model dependencies."""
    return MLEngineService(
        data_service=data_service,
        model_store=model_store,
        max_train_rows=settings.max_train_rows,
        max_ohe_categories=settings.max_ohe_categories,
    )


@router.get(
    "/algorithms",
    response_model=AlgorithmCatalogResponse,
    summary="List supported ML algorithms and hyperparameters",
)
def get_algorithms(
    ml_service: MLEngineService = Depends(get_ml_engine_service),
) -> AlgorithmCatalogResponse:
    """Return all allowlisted classification and regression algorithms."""
    return ml_service.get_algorithm_catalog()


@router.post(
    "/inspect-target",
    response_model=TargetInspectResponse,
    summary="Inspect a dataset target column and candidate features",
)
def inspect_target(
    payload: TargetInspectRequest,
    dataset_store: LocalDatasetStore = Depends(get_dataset_store),
    ml_service: MLEngineService = Depends(get_ml_engine_service),
) -> TargetInspectResponse:
    """Inspect target usability, task suggestion, and feature schemas for a dataset."""
    metadata = dataset_store.get_metadata(payload.dataset_id)
    csv_path = dataset_store.get_dataset_path(payload.dataset_id)
    return ml_service.inspect_target(
        metadata=metadata,
        csv_path=csv_path,
        target_column=payload.target_column,
        task_type_override=payload.task_type_override,
    )


@router.post(
    "/train",
    response_model=TrainedModelDetail,
    status_code=status.HTTP_201_CREATED,
    summary="Train, evaluate, and save an ML model pipeline",
)
def train_model(
    payload: TrainModelRequest,
    dataset_store: LocalDatasetStore = Depends(get_dataset_store),
    ml_service: MLEngineService = Depends(get_ml_engine_service),
) -> TrainedModelDetail:
    """Train a Scikit-learn preprocessing + estimator pipeline and persist it."""
    metadata = dataset_store.get_metadata(payload.dataset_id)
    csv_path = dataset_store.get_dataset_path(payload.dataset_id)
    return ml_service.train_model(
        metadata=metadata,
        csv_path=csv_path,
        target_column=payload.target_column,
        algorithm=payload.algorithm,
        feature_columns=payload.feature_columns,
        task_type_override=payload.task_type_override,
        hyperparameters=payload.hyperparameters,
        preprocessing=payload.preprocessing,
        model_name=payload.model_name,
    )


@router.get(
    "/models",
    response_model=ModelListResponse,
    summary="List saved trained ML models",
)
def list_models(
    ml_service: MLEngineService = Depends(get_ml_engine_service),
) -> ModelListResponse:
    """Return summaries of all persisted ML models sorted newest first."""
    return ml_service.list_models()


@router.get(
    "/models/{model_id}",
    response_model=TrainedModelDetail,
    summary="Get complete details for a saved ML model",
)
def get_model(
    model_id: str,
    ml_service: MLEngineService = Depends(get_ml_engine_service),
) -> TrainedModelDetail:
    """Return configuration, evaluation metrics, feature schema, and importance."""
    return ml_service.get_model(model_id)


@router.post(
    "/models/{model_id}/predict",
    response_model=PredictResponse,
    summary="Run single or batch inference using a saved ML model",
)
def predict_with_model(
    model_id: str,
    payload: PredictRequest,
    ml_service: MLEngineService = Depends(get_ml_engine_service),
) -> PredictResponse:
    """Predict target values (and class probabilities) for new input records."""
    return ml_service.predict(model_id=model_id, records=payload.records)


@router.post(
    "/compare",
    response_model=ModelCompareResponse,
    summary="Compare two or more compatible saved ML models",
)
def compare_models(
    payload: ModelCompareRequest,
    ml_service: MLEngineService = Depends(get_ml_engine_service),
) -> ModelCompareResponse:
    """Validate compatibility and compare metrics across saved models."""
    return ml_service.compare_models(payload.model_ids)


@router.delete(
    "/models/{model_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete a saved ML model",
)
def delete_model(
    model_id: str,
    ml_service: MLEngineService = Depends(get_ml_engine_service),
) -> dict[str, str]:
    """Delete a trained model artifact and its metadata sidecar."""
    ml_service.delete_model(model_id)
    return {"status": "deleted", "model_id": model_id}

