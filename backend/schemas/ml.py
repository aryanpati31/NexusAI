"""Pydantic schemas for the Phase 2 Machine Learning Engine."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.schemas.dataset import LogicalType

TaskType = Literal["classification", "regression"]

AlgorithmId = Literal[
    "logistic_regression",
    "decision_tree_classifier",
    "random_forest_classifier",
    "knn_classifier",
    "linear_regression",
    "decision_tree_regressor",
    "random_forest_regressor",
]

NumericImputation = Literal["mean", "median", "most_frequent"]
CategoricalImputation = Literal["most_frequent", "constant"]
NumericScaling = Literal["standard", "minmax", "none"]
CategoricalEncoding = Literal["onehot", "ordinal"]


class PreprocessingConfig(BaseModel):
    """Configurable preprocessing and train/test split options."""

    model_config = ConfigDict(extra="forbid")

    numeric_imputation: NumericImputation = "median"
    categorical_imputation: CategoricalImputation = "most_frequent"
    numeric_scaling: NumericScaling = "standard"
    categorical_encoding: CategoricalEncoding = "onehot"
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    random_state: int = Field(default=42, ge=0, le=99_999)
    stratify: bool = True


class HyperparameterSpec(BaseModel):
    """Metadata describing one allowlisted estimator hyperparameter."""

    name: str
    param_type: Literal["int", "float", "bool", "enum"]
    default: int | float | bool | str
    min_value: int | float | None = None
    max_value: int | float | None = None
    choices: list[str] | None = None
    description: str


class AlgorithmSpec(BaseModel):
    """Describes one supported Scikit-learn algorithm and its tunable bounds."""

    id: AlgorithmId
    name: str
    task_type: TaskType
    supports_feature_importance: bool
    description: str
    hyperparameters: list[HyperparameterSpec]


class AlgorithmCatalogResponse(BaseModel):
    """Catalog of all supported classification and regression algorithms."""

    classification: list[AlgorithmSpec]
    regression: list[AlgorithmSpec]


class FeatureSchema(BaseModel):
    """Schema and summary metadata for a candidate ML input feature column."""

    name: str
    pandas_dtype: str
    logical_type: LogicalType
    missing_count: int = Field(ge=0)
    missing_percentage: float = Field(ge=0.0, le=100.0)
    unique_count: int = Field(ge=0)
    sample_values: list[str | int | float | bool] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    min_value: float | None = None
    max_value: float | None = None
    is_supported: bool = True
    warning: str | None = None


class TargetInspectRequest(BaseModel):
    """Request body for inspecting a dataset target column and candidate features."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(min_length=1, max_length=64)
    target_column: str = Field(min_length=1, max_length=200)
    task_type_override: TaskType | None = None


class TargetInspectResponse(BaseModel):
    """Inspection result including task-type suggestion, warnings, and feature schemas."""

    dataset_id: str
    original_filename: str
    target_column: str
    target_pandas_dtype: str
    target_logical_type: LogicalType
    total_rows: int = Field(ge=0)
    usable_rows: int = Field(ge=0)
    missing_target_rows: int = Field(ge=0)
    unique_target_values: int = Field(ge=0)
    suggested_task_type: TaskType
    effective_task_type: TaskType
    is_manual_override: bool
    is_ambiguous: bool
    detection_reason: str
    class_labels: list[str] = Field(default_factory=list)
    features: list[FeatureSchema]
    unsupported_columns: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class TrainModelRequest(BaseModel):
    """Request body for training and persisting a Scikit-learn pipeline."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(min_length=1, max_length=64)
    target_column: str = Field(min_length=1, max_length=200)
    feature_columns: list[str] | None = Field(default=None, min_length=1, max_length=200)
    task_type_override: TaskType | None = None
    algorithm: AlgorithmId
    hyperparameters: dict[str, int | float | bool | str] = Field(default_factory=dict)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    model_name: str | None = Field(default=None, max_length=120)


class ActualVsPredictedPoint(BaseModel):
    """Single evaluation sample point for regression diagnostic charts."""

    actual: float
    predicted: float
    residual: float


class ClassificationMetrics(BaseModel):
    """Evaluation metrics and confusion matrix for classification models."""

    accuracy: float | None = None
    precision_weighted: float | None = None
    recall_weighted: float | None = None
    f1_weighted: float | None = None
    class_labels: list[str]
    confusion_matrix: list[list[int]]


class RegressionMetrics(BaseModel):
    """Evaluation metrics and chart points for regression models."""

    mae: float | None = None
    mse: float | None = None
    rmse: float | None = None
    r2: float | None = None
    actual_vs_predicted: list[ActualVsPredictedPoint] = Field(default_factory=list)


class FeatureImportanceItem(BaseModel):
    """Normalized importance score mapped to an original input feature."""

    feature: str
    importance: float = Field(ge=0.0)


class FeatureImportanceResult(BaseModel):
    """Feature importance output or explanation when unsupported by the estimator."""

    available: bool
    method: str | None = None
    message: str | None = None
    items: list[FeatureImportanceItem] = Field(default_factory=list)


class TrainedModelSummary(BaseModel):
    """Summary metadata for a saved ML model."""

    model_id: str
    model_name: str
    dataset_id: str
    dataset_filename: str
    dataset_sha256: str
    target_column: str
    task_type: TaskType
    algorithm: AlgorithmId
    algorithm_name: str
    train_rows: int = Field(ge=1)
    test_rows: int = Field(ge=1)
    feature_count: int = Field(ge=1)
    primary_metric_name: str
    primary_metric_value: float | None = None
    training_duration_ms: int = Field(ge=0)
    artifact_size_bytes: int = Field(ge=1)
    created_at_utc: datetime


class TrainedModelDetail(TrainedModelSummary):
    """Full persisted configuration, evaluation metrics, and feature schema."""

    preprocessing: PreprocessingConfig
    hyperparameters: dict[str, int | float | bool | str]
    feature_columns: list[str]
    feature_schema: list[FeatureSchema]
    classification_metrics: ClassificationMetrics | None = None
    regression_metrics: RegressionMetrics | None = None
    feature_importance: FeatureImportanceResult
    warnings: list[str] = Field(default_factory=list)


class ModelListResponse(BaseModel):
    """Response schema listing saved trained models."""

    models: list[TrainedModelSummary]
    total: int = Field(ge=0)


class ModelCompareRequest(BaseModel):
    """Request body for comparing two or more compatible saved models."""

    model_config = ConfigDict(extra="forbid")

    model_ids: list[str] = Field(min_length=2, max_length=20)


class ComparedModelEntry(BaseModel):
    """Metrics entry for one model inside a comparison response."""

    model_id: str
    model_name: str
    algorithm: AlgorithmId
    algorithm_name: str
    training_duration_ms: int = Field(ge=0)
    classification_metrics: ClassificationMetrics | None = None
    regression_metrics: RegressionMetrics | None = None
    created_at_utc: datetime


class ModelCompareResponse(BaseModel):
    """Validated side-by-side comparison across compatible models."""

    dataset_id: str
    dataset_filename: str
    dataset_sha256: str
    target_column: str
    task_type: TaskType
    test_size: float
    random_state: int
    stratify: bool
    best_model_id: str
    ranking_metric: str
    models: list[ComparedModelEntry]


class PredictRequest(BaseModel):
    """Request body for single or batch inference (max 100 records)."""

    model_config = ConfigDict(extra="forbid")

    records: list[dict[str, Any]] = Field(min_length=1, max_length=100)


class PredictionRowResult(BaseModel):
    """Predicted output and optional class probabilities for one input record."""

    index: int = Field(ge=0)
    prediction: str | int | float | bool
    probabilities: dict[str, float] | None = None


class PredictResponse(BaseModel):
    """Prediction response returned by inference."""

    model_id: str
    model_name: str
    task_type: TaskType
    algorithm: AlgorithmId
    prediction_count: int = Field(ge=1)
    results: list[PredictionRowResult]

