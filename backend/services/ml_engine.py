"""Machine Learning Engine service: catalog, inspection, training, comparison, and inference."""

import logging
import math
from pathlib import Path
import time
from typing import Any

from fastapi import status
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from backend.core.exceptions import NexusAIError
from backend.schemas.ml import (
    ActualVsPredictedPoint,
    AlgorithmCatalogResponse,
    AlgorithmId,
    AlgorithmSpec,
    ClassificationMetrics,
    ComparedModelEntry,
    FeatureImportanceItem,
    FeatureImportanceResult,
    FeatureSchema,
    HyperparameterSpec,
    ModelCompareResponse,
    ModelListResponse,
    PredictionRowResult,
    PredictResponse,
    PreprocessingConfig,
    RegressionMetrics,
    TargetInspectResponse,
    TaskType,
    TrainedModelDetail,
    TrainedModelSummary,
)
from backend.services.data_intelligence import (
    DataIntelligenceService,
    detect_logical_type,
    safe_cell_value,
    safe_float,
)
from backend.storage.file_store import StoredDatasetMetadata
from backend.storage.model_store import LocalModelStore, StoredModelMetadata

logger = logging.getLogger("nexusai.services.ml_engine")

_MIN_USABLE_ROWS = 10
_AMBIGUOUS_CLASS_MAX_UNIQUE = 10
_AMBIGUOUS_REG_MAX_UNIQUE = 20
_SAMPLE_VALUES_LIMIT = 5
_MAX_CHART_POINTS = 200
_MAX_PREDICT_RECORDS = 100

_CLASSIFICATION_ALGORITHMS: list[AlgorithmSpec] = [
    AlgorithmSpec(
        id="logistic_regression",
        name="Logistic Regression",
        task_type="classification",
        supports_feature_importance=True,
        description="Linear probabilistic classifier well-suited for linearly separable tabular data.",
        hyperparameters=[
            HyperparameterSpec(
                name="C",
                param_type="float",
                default=1.0,
                min_value=0.001,
                max_value=100.0,
                description="Inverse regularization strength (smaller values apply stronger regularization).",
            ),
            HyperparameterSpec(
                name="max_iter",
                param_type="int",
                default=500,
                min_value=100,
                max_value=2000,
                description="Maximum solver iterations for convergence.",
            ),
        ],
    ),
    AlgorithmSpec(
        id="decision_tree_classifier",
        name="Decision Tree Classifier",
        task_type="classification",
        supports_feature_importance=True,
        description="Interpretable rule-based tree classifier capturing non-linear feature splits.",
        hyperparameters=[
            HyperparameterSpec(
                name="max_depth",
                param_type="int",
                default=6,
                min_value=1,
                max_value=30,
                description="Maximum tree depth to limit overfitting.",
            ),
            HyperparameterSpec(
                name="min_samples_split",
                param_type="int",
                default=2,
                min_value=2,
                max_value=50,
                description="Minimum samples required to split an internal node.",
            ),
            HyperparameterSpec(
                name="criterion",
                param_type="enum",
                default="gini",
                choices=["gini", "entropy"],
                description="Impurity metric used to evaluate splits.",
            ),
        ],
    ),
    AlgorithmSpec(
        id="random_forest_classifier",
        name="Random Forest Classifier",
        task_type="classification",
        supports_feature_importance=True,
        description="Ensemble of bagged decision trees offering strong accuracy and variance reduction.",
        hyperparameters=[
            HyperparameterSpec(
                name="n_estimators",
                param_type="int",
                default=100,
                min_value=10,
                max_value=300,
                description="Number of trees in the forest.",
            ),
            HyperparameterSpec(
                name="max_depth",
                param_type="int",
                default=10,
                min_value=1,
                max_value=30,
                description="Maximum depth of each decision tree.",
            ),
            HyperparameterSpec(
                name="min_samples_split",
                param_type="int",
                default=2,
                min_value=2,
                max_value=50,
                description="Minimum samples required to split an internal node.",
            ),
        ],
    ),
    AlgorithmSpec(
        id="knn_classifier",
        name="K-Nearest Neighbors",
        task_type="classification",
        supports_feature_importance=False,
        description="Distance-based non-parametric classifier predicting from nearest training examples.",
        hyperparameters=[
            HyperparameterSpec(
                name="n_neighbors",
                param_type="int",
                default=5,
                min_value=1,
                max_value=50,
                description="Number of nearest neighbors evaluated for voting.",
            ),
            HyperparameterSpec(
                name="weights",
                param_type="enum",
                default="uniform",
                choices=["uniform", "distance"],
                description="Neighbor weighting strategy.",
            ),
        ],
    ),
]

_REGRESSION_ALGORITHMS: list[AlgorithmSpec] = [
    AlgorithmSpec(
        id="linear_regression",
        name="Linear Regression",
        task_type="regression",
        supports_feature_importance=True,
        description="Ordinary least squares regression modeling linear relationships with numeric targets.",
        hyperparameters=[
            HyperparameterSpec(
                name="fit_intercept",
                param_type="bool",
                default=True,
                description="Whether to estimate an intercept term.",
            ),
        ],
    ),
    AlgorithmSpec(
        id="decision_tree_regressor",
        name="Decision Tree Regressor",
        task_type="regression",
        supports_feature_importance=True,
        description="Non-linear tree regressor partitioning the feature space into piecewise constant regions.",
        hyperparameters=[
            HyperparameterSpec(
                name="max_depth",
                param_type="int",
                default=6,
                min_value=1,
                max_value=30,
                description="Maximum tree depth to limit overfitting.",
            ),
            HyperparameterSpec(
                name="min_samples_split",
                param_type="int",
                default=2,
                min_value=2,
                max_value=50,
                description="Minimum samples required to split an internal node.",
            ),
            HyperparameterSpec(
                name="criterion",
                param_type="enum",
                default="squared_error",
                choices=["squared_error", "absolute_error"],
                description="Loss function used to evaluate regression splits.",
            ),
        ],
    ),
    AlgorithmSpec(
        id="random_forest_regressor",
        name="Random Forest Regressor",
        task_type="regression",
        supports_feature_importance=True,
        description="Ensemble of decision tree regressors delivering robust continuous predictions.",
        hyperparameters=[
            HyperparameterSpec(
                name="n_estimators",
                param_type="int",
                default=100,
                min_value=10,
                max_value=300,
                description="Number of trees in the forest.",
            ),
            HyperparameterSpec(
                name="max_depth",
                param_type="int",
                default=10,
                min_value=1,
                max_value=30,
                description="Maximum depth of each decision tree.",
            ),
            HyperparameterSpec(
                name="min_samples_split",
                param_type="int",
                default=2,
                min_value=2,
                max_value=50,
                description="Minimum samples required to split an internal node.",
            ),
        ],
    ),
]


_ALL_ALGORITHMS: dict[AlgorithmId, AlgorithmSpec] = {
    spec.id: spec for spec in (*_CLASSIFICATION_ALGORITHMS, *_REGRESSION_ALGORITHMS)
}


class MLEngineService:
    """Provides ML catalog, inspection, training, comparison, and inference."""

    def __init__(
        self,
        data_service: DataIntelligenceService | None = None,
        model_store: LocalModelStore | None = None,
        max_train_rows: int = 50_000,
        max_ohe_categories: int = 50,
    ) -> None:
        self.data_service = data_service or DataIntelligenceService()
        self.model_store = model_store
        self.max_train_rows = max_train_rows
        self.max_ohe_categories = max_ohe_categories

    def _require_model_store(self) -> LocalModelStore:
        if self.model_store is None:
            raise NexusAIError(
                message="Model storage is not configured for this service instance.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="MODEL_STORE_UNAVAILABLE",
            )
        return self.model_store

    def get_algorithm_catalog(self) -> AlgorithmCatalogResponse:
        """Return the allowlisted Phase 2 classification and regression algorithms."""
        return AlgorithmCatalogResponse(
            classification=_CLASSIFICATION_ALGORITHMS,
            regression=_REGRESSION_ALGORITHMS,
        )

    def _suggest_task_type(
        self,
        target_column: str,
        target_series: pd.Series,
        target_logical_type: str,
    ) -> tuple[TaskType, bool, str]:
        """Suggest classification or regression and explain any numeric ambiguity."""
        unique_count = int(target_series.nunique())
        usable_count = int(len(target_series))

        if target_logical_type in ("categorical", "boolean"):
            return (
                "classification",
                False,
                f"Target '{target_column}' is {target_logical_type} with {unique_count} distinct classes; suggested classification.",
            )

        arr = target_series.to_numpy(dtype=float)
        is_integer_like = bool(np.all(np.isclose(arr % 1, 0)))

        if is_integer_like and unique_count <= _AMBIGUOUS_CLASS_MAX_UNIQUE and (
            usable_count > unique_count or unique_count == 2
        ):
            return (
                "classification",
                True,
                (
                    f"Numeric target '{target_column}' has only {unique_count} discrete integer values. "
                    "Suggested classification as class labels, though regression may fit if values represent "
                    "ordered numeric quantities—use manual task override if needed."
                ),
            )

        if is_integer_like and unique_count <= _AMBIGUOUS_REG_MAX_UNIQUE and usable_count >= 40:
            return (
                "regression",
                True,
                (
                    f"Numeric target '{target_column}' has {unique_count} discrete integer values. "
                    "Suggested regression, though classification may apply if values encode discrete classes—"
                    "use manual task override if needed."
                ),
            )

        return (
            "regression",
            False,
            f"Continuous or high-cardinality numeric target '{target_column}' ({unique_count} unique values); suggested regression.",
        )

    def _extract_feature_schemas(
        self, df: pd.DataFrame, target_column: str
    ) -> tuple[list[FeatureSchema], list[str], list[str]]:
        """Build FeatureSchema records and collect unsupported/high-cardinality warnings."""
        total_rows = int(len(df))
        features: list[FeatureSchema] = []
        unsupported_columns: list[str] = []
        warnings: list[str] = []

        for col_name in df.columns:
            if col_name == target_column:
                continue

            series = df[col_name]
            logical_type = detect_logical_type(series)
            missing_count = int(series.isna().sum())
            missing_pct = (
                round((missing_count / total_rows) * 100.0, 2)
                if total_rows > 0
                else 0.0
            )
            unique_count = int(series.nunique(dropna=True))

            non_null = series.dropna()
            sample_values: list[str | int | float | bool] = []
            for raw_val in non_null.head(_SAMPLE_VALUES_LIMIT).tolist():
                safe_val = safe_cell_value(raw_val)
                if safe_val is not None:
                    sample_values.append(safe_val)

            categories: list[str] = []
            min_value: float | None = None
            max_value: float | None = None
            is_supported = True
            col_warning: str | None = None

            if logical_type == "datetime":
                is_supported = False
                col_warning = (
                    f"Column '{col_name}' was detected as date/datetime, which is not supported "
                    "directly by Phase 2 tabular estimators and will be excluded from training."
                )
                unsupported_columns.append(col_name)
                warnings.append(col_warning)
            elif logical_type == "numeric":
                finite = non_null.replace([np.inf, -np.inf], np.nan).dropna()
                if not finite.empty:
                    min_value = safe_float(finite.min())
                    max_value = safe_float(finite.max())
                else:
                    col_warning = f"Numeric column '{col_name}' has no finite non-null values."
                    warnings.append(col_warning)
            else:
                top_cats = (
                    non_null.astype(str)
                    .value_counts()
                    .head(self.max_ohe_categories)
                    .index.tolist()
                )
                categories = [str(cat) for cat in top_cats]
                if unique_count > self.max_ohe_categories:
                    col_warning = (
                        f"Categorical column '{col_name}' has {unique_count} unique values; "
                        f"One-Hot Encoding will cap infrequent categories at {self.max_ohe_categories}."
                    )
                    warnings.append(col_warning)

            features.append(
                FeatureSchema(
                    name=col_name,
                    pandas_dtype=str(series.dtype),
                    logical_type=logical_type,
                    missing_count=missing_count,
                    missing_percentage=missing_pct,
                    unique_count=unique_count,
                    sample_values=sample_values,
                    categories=categories,
                    min_value=min_value,
                    max_value=max_value,
                    is_supported=is_supported,
                    warning=col_warning,
                )
            )

        return features, unsupported_columns, warnings

    def inspect_target(
        self,
        metadata: StoredDatasetMetadata,
        csv_path: Path,
        target_column: str,
        task_type_override: TaskType | None = None,
    ) -> TargetInspectResponse:
        """Load dataset via DataIntelligenceService, detect task type, and validate usability."""
        df = self.data_service.load_dataframe(csv_path, max_rows=self.max_train_rows)

        if target_column not in df.columns:
            raise NexusAIError(
                message=f"Target column '{target_column}' was not found in '{metadata.original_filename}'.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="TARGET_NOT_FOUND",
            )

        if len(df.columns) < 2:
            raise NexusAIError(
                message="Dataset must contain at least one feature column in addition to the target column.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="NO_FEATURE_COLUMNS",
            )

        raw_target = df[target_column]
        target_logical_type = detect_logical_type(raw_target)
        if target_logical_type == "datetime":
            raise NexusAIError(
                message=f"Target column '{target_column}' is a date/datetime column and cannot be used as a training target.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="UNSUPPORTED_TARGET_TYPE",
            )

        warnings: list[str] = []
        total_rows = int(len(df))
        if target_logical_type == "numeric":
            inf_mask = np.isinf(raw_target.fillna(0).to_numpy(dtype=float))
            if bool(inf_mask.any()):
                warnings.append(
                    f"Dropped {int(inf_mask.sum())} row(s) with infinite values in target '{target_column}'."
                )
            usable_target = raw_target.replace([np.inf, -np.inf], np.nan).dropna()
        else:
            usable_target = raw_target.dropna()

        usable_rows = int(len(usable_target))
        missing_target_rows = total_rows - usable_rows
        if missing_target_rows > 0:
            warnings.append(
                f"{missing_target_rows} row(s) with missing target values will be excluded during training."
            )

        if usable_rows < _MIN_USABLE_ROWS:
            raise NexusAIError(
                message=(
                    f"Target '{target_column}' has only {usable_rows} usable row(s); "
                    f"at least {_MIN_USABLE_ROWS} non-null target rows are required."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INSUFFICIENT_ROWS",
            )

        suggested_task, is_ambiguous, detection_reason = self._suggest_task_type(
            target_column=target_column,
            target_series=usable_target,
            target_logical_type=target_logical_type,
        )

        if task_type_override == "regression" and target_logical_type in ("categorical", "boolean"):
            raise NexusAIError(
                message=(
                    f"Cannot override target '{target_column}' ({target_logical_type}) to regression; "
                    "regression requires a numeric target."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="TASK_OVERRIDE_INVALID",
            )

        effective_task: TaskType = task_type_override or suggested_task
        is_manual_override = (
            task_type_override is not None and task_type_override != suggested_task
        )

        unique_target_values = int(usable_target.nunique())
        class_labels: list[str] = []
        if effective_task == "classification":
            if unique_target_values < 2:
                raise NexusAIError(
                    message=f"Classification target '{target_column}' must have at least 2 distinct classes.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="INSUFFICIENT_CLASSES",
                )

            value_counts = usable_target.astype(str).value_counts()
            class_labels = sorted(value_counts.index.tolist())[:50]
            if int(value_counts.min()) < 2:
                warnings.append(
                    "At least one target class has fewer than 2 samples; stratified train/test splitting will be disabled."
                )
            if unique_target_values > 50:
                warnings.append(
                    f"Target '{target_column}' has {unique_target_values} distinct values; consider regression if the target is continuous."
                )

        features, unsupported_columns, feature_warnings = self._extract_feature_schemas(
            df, target_column
        )
        warnings.extend(feature_warnings)

        if not any(feat.is_supported for feat in features):
            raise NexusAIError(
                message="No supported feature columns remain after excluding unsupported date/datetime columns.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="NO_USABLE_FEATURES",
            )

        logger.info(
            "Inspected target '%s' on %s (suggested=%s, effective=%s, usable_rows=%d)",
            target_column,
            metadata.dataset_id,
            suggested_task,
            effective_task,
            usable_rows,
        )

        return TargetInspectResponse(
            dataset_id=metadata.dataset_id,
            original_filename=metadata.original_filename,
            target_column=target_column,
            target_pandas_dtype=str(raw_target.dtype),
            target_logical_type=target_logical_type,
            total_rows=total_rows,
            usable_rows=usable_rows,
            missing_target_rows=missing_target_rows,
            unique_target_values=unique_target_values,
            suggested_task_type=suggested_task,
            effective_task_type=effective_task,
            is_manual_override=is_manual_override,
            is_ambiguous=is_ambiguous,
            detection_reason=detection_reason,
            class_labels=class_labels,
            features=features,
            unsupported_columns=unsupported_columns,
            warnings=warnings,
        )

    def _validate_hyperparameters(
        self,
        algo_spec: AlgorithmSpec,
        raw_params: dict[str, int | float | bool | str],
        train_row_count: int,
    ) -> dict[str, int | float | bool | str]:
        """Validate user hyperparameters strictly against per-algorithm allowlists and bounds."""
        spec_by_name = {spec.name: spec for spec in algo_spec.hyperparameters}
        unknown_keys = sorted(set(raw_params.keys()) - set(spec_by_name.keys()))
        if unknown_keys:
            raise NexusAIError(
                message=f"Unsupported hyperparameter(s) for {algo_spec.name}: {', '.join(unknown_keys)}.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_HYPERPARAMETERS",
            )

        validated: dict[str, int | float | bool | str] = {}
        for name, spec in spec_by_name.items():
            value = raw_params.get(name, spec.default)
            if spec.param_type == "bool":
                if not isinstance(value, bool):
                    raise NexusAIError(
                        message=f"Hyperparameter '{name}' must be a boolean.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="INVALID_HYPERPARAMETERS",
                    )
                validated[name] = value
            elif spec.param_type == "int":
                if not isinstance(value, int) or isinstance(value, bool):
                    raise NexusAIError(
                        message=f"Hyperparameter '{name}' must be an integer.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="INVALID_HYPERPARAMETERS",
                    )
                if (spec.min_value is not None and value < spec.min_value) or (
                    spec.max_value is not None and value > spec.max_value
                ):
                    raise NexusAIError(
                        message=f"Hyperparameter '{name}' must be between {spec.min_value} and {spec.max_value}.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="INVALID_HYPERPARAMETERS",
                    )
                validated[name] = value
            elif spec.param_type == "float":
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    raise NexusAIError(
                        message=f"Hyperparameter '{name}' must be numeric.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="INVALID_HYPERPARAMETERS",
                    )
                numeric_val = float(value)
                if not math.isfinite(numeric_val):
                    raise NexusAIError(
                        message=f"Hyperparameter '{name}' must be finite.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="INVALID_HYPERPARAMETERS",
                    )
                if (spec.min_value is not None and numeric_val < spec.min_value) or (
                    spec.max_value is not None and numeric_val > spec.max_value
                ):
                    raise NexusAIError(
                        message=f"Hyperparameter '{name}' must be between {spec.min_value} and {spec.max_value}.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="INVALID_HYPERPARAMETERS",
                    )
                validated[name] = numeric_val
            elif spec.param_type == "enum":
                if not isinstance(value, str) or value not in (spec.choices or []):
                    raise NexusAIError(
                        message=f"Hyperparameter '{name}' must be one of: {', '.join(spec.choices or [])}.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="INVALID_HYPERPARAMETERS",
                    )
                validated[name] = value

        if algo_spec.id == "knn_classifier" and int(validated["n_neighbors"]) > train_row_count:
            raise NexusAIError(
                message=(
                    f"KNN hyperparameter 'n_neighbors' ({validated['n_neighbors']}) cannot exceed "
                    f"the training split size ({train_row_count})."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_HYPERPARAMETERS",
            )

        return validated

    def _build_estimator(
        self,
        algorithm: AlgorithmId,
        params: dict[str, int | float | bool | str],
        random_state: int,
    ) -> Any:
        """Instantiate an allowlisted Scikit-learn estimator with bounded CPU usage."""
        if algorithm == "logistic_regression":
            return LogisticRegression(
                C=float(params["C"]),
                max_iter=int(params["max_iter"]),
                random_state=random_state,
            )
        if algorithm == "decision_tree_classifier":
            return DecisionTreeClassifier(
                max_depth=int(params["max_depth"]),
                min_samples_split=int(params["min_samples_split"]),
                criterion=str(params["criterion"]),
                random_state=random_state,
            )
        if algorithm == "random_forest_classifier":
            return RandomForestClassifier(
                n_estimators=int(params["n_estimators"]),
                max_depth=int(params["max_depth"]),
                min_samples_split=int(params["min_samples_split"]),
                random_state=random_state,
                n_jobs=1,
            )
        if algorithm == "knn_classifier":
            return KNeighborsClassifier(
                n_neighbors=int(params["n_neighbors"]),
                weights=str(params["weights"]),
                n_jobs=1,
            )
        if algorithm == "linear_regression":
            return LinearRegression(fit_intercept=bool(params["fit_intercept"]))
        if algorithm == "decision_tree_regressor":
            return DecisionTreeRegressor(
                max_depth=int(params["max_depth"]),
                min_samples_split=int(params["min_samples_split"]),
                criterion=str(params["criterion"]),
                random_state=random_state,
            )
        if algorithm == "random_forest_regressor":
            return RandomForestRegressor(
                n_estimators=int(params["n_estimators"]),
                max_depth=int(params["max_depth"]),
                min_samples_split=int(params["min_samples_split"]),
                random_state=random_state,
                n_jobs=1,
            )
        raise NexusAIError(
            message=f"Unsupported algorithm '{algorithm}'.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="UNSUPPORTED_ALGORITHM",
        )

    def _build_preprocessor(
        self,
        numeric_features: list[str],
        categorical_features: list[str],
        preprocessing: PreprocessingConfig,
    ) -> ColumnTransformer:
        """Construct a ColumnTransformer fitted strictly on training data."""
        transformers: list[tuple[str, Any, list[str]]] = []

        if numeric_features:
            num_steps: list[tuple[str, Any]] = [
                ("imputer", SimpleImputer(strategy=preprocessing.numeric_imputation)),
            ]
            if preprocessing.numeric_scaling == "standard":
                num_steps.append(("scaler", StandardScaler()))
            elif preprocessing.numeric_scaling == "minmax":
                num_steps.append(("scaler", MinMaxScaler()))
            transformers.append(("numeric", Pipeline(num_steps), numeric_features))

        if categorical_features:
            if preprocessing.categorical_imputation == "constant":
                cat_imputer = SimpleImputer(
                    strategy="constant", fill_value="__missing__", missing_values=np.nan
                )
            else:
                cat_imputer = SimpleImputer(
                    strategy="most_frequent", missing_values=np.nan
                )

            if preprocessing.categorical_encoding == "onehot":
                cat_encoder: Any = OneHotEncoder(
                    handle_unknown="ignore",
                    max_categories=self.max_ohe_categories,
                    sparse_output=True,
                )
            else:
                cat_encoder = OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                )

            transformers.append(
                (
                    "categorical",
                    Pipeline([("imputer", cat_imputer), ("encoder", cat_encoder)]),
                    categorical_features,
                )
            )

        return ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            sparse_threshold=0.8,
        )

    def _prepare_feature_frame(
        self, df: pd.DataFrame, feature_schemas: list[FeatureSchema]
    ) -> pd.DataFrame:
        """Normalize feature columns while preserving missing values as NaN for imputation."""
        data: dict[str, pd.Series] = {}
        for feat in feature_schemas:
            series = df[feat.name]
            if feat.logical_type == "numeric":
                numeric = pd.to_numeric(series, errors="coerce").replace(
                    [np.inf, -np.inf], np.nan
                )
                data[feat.name] = numeric.astype(float)
            else:
                # Keep missing entries as np.nan so SimpleImputer does not treat them as 'nan'.
                cleaned = series.where(series.notna(), np.nan)
                non_null_mask = cleaned.notna()
                normalized = pd.Series(np.nan, index=series.index, dtype=object)
                normalized.loc[non_null_mask] = cleaned.loc[non_null_mask].astype(str)
                data[feat.name] = normalized
        return pd.DataFrame(data, index=df.index)

    def _prepare_target_series(
        self,
        raw_target: pd.Series,
        target_logical_type: str,
        effective_task: TaskType,
    ) -> pd.Series:
        """Convert usable target values to clean types suitable for Scikit-learn."""
        if effective_task == "regression":
            return pd.to_numeric(raw_target, errors="coerce").astype(float)

        if target_logical_type == "boolean":
            return raw_target.astype(bool)
        if target_logical_type == "numeric":
            arr = raw_target.to_numpy(dtype=float)
            if np.all(np.isclose(arr % 1, 0)):
                return raw_target.astype(int)
        return raw_target.astype(str)

    def _extract_feature_importance(
        self,
        pipeline: Pipeline,
        algo_spec: AlgorithmSpec,
        numeric_features: list[str],
        categorical_features: list[str],
        preprocessing: PreprocessingConfig,
    ) -> FeatureImportanceResult:
        """Aggregate model importance or coefficients back to original input feature names."""
        if not algo_spec.supports_feature_importance:
            return FeatureImportanceResult(
                available=False,
                message=(
                    f"{algo_spec.name} is a non-parametric distance model and does not "
                    "produce intrinsic feature importances."
                ),
            )

        estimator = pipeline.named_steps["estimator"]
        preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]

        if hasattr(estimator, "feature_importances_"):
            raw_scores = np.asarray(estimator.feature_importances_, dtype=float)
            method = "tree_impurity_importance"
        elif hasattr(estimator, "coef_"):
            coef = np.asarray(estimator.coef_, dtype=float)
            if coef.ndim == 2:
                raw_scores = np.mean(np.abs(coef), axis=0)
            else:
                raw_scores = np.abs(coef)
            method = "coefficient_magnitude"
        else:
            return FeatureImportanceResult(
                available=False,
                message=f"Feature importance is unavailable for {algo_spec.name}.",
            )

        # Map transformed indices back to original feature names via positional prefixes.
        transformed_to_original: list[str] = []
        if numeric_features:
            transformed_to_original.extend(numeric_features)
        if categorical_features:
            if preprocessing.categorical_encoding == "onehot":
                cat_pipe = preprocessor.named_transformers_["categorical"]
                ohe: OneHotEncoder = cat_pipe.named_steps["encoder"]
                placeholders = [f"__col_{idx}__" for idx in range(len(categorical_features))]
                for out_name in ohe.get_feature_names_out(placeholders):
                    prefix = str(out_name).split("__col_", 1)[1].split("__", 1)[0]
                    transformed_to_original.append(categorical_features[int(prefix)])
            else:
                transformed_to_original.extend(categorical_features)

        if len(transformed_to_original) != len(raw_scores):
            return FeatureImportanceResult(
                available=False,
                message="Could not align transformed features with original column names.",
            )

        totals: dict[str, float] = {
            name: 0.0 for name in (*numeric_features, *categorical_features)
        }
        for orig_name, score in zip(transformed_to_original, raw_scores):
            if math.isfinite(float(score)):
                totals[orig_name] = totals.get(orig_name, 0.0) + abs(float(score))

        grand_total = sum(totals.values())
        items = [
            FeatureImportanceItem(
                feature=name,
                importance=round(score / grand_total, 6) if grand_total > 0 else 0.0,
            )
            for name, score in totals.items()
        ]
        items.sort(key=lambda item: item.importance, reverse=True)

        return FeatureImportanceResult(
            available=True,
            method=method,
            items=items,
        )

    def _to_model_summary(self, metadata: StoredModelMetadata) -> TrainedModelSummary:
        """Convert StoredModelMetadata to TrainedModelSummary."""
        details = metadata.details
        algo_spec = _ALL_ALGORITHMS.get(metadata.algorithm)  # type: ignore[arg-type]
        algo_name = algo_spec.name if algo_spec else metadata.algorithm
        return TrainedModelSummary(
            model_id=metadata.model_id,
            model_name=metadata.model_name,
            dataset_id=metadata.dataset_id,
            dataset_filename=metadata.dataset_filename,
            dataset_sha256=metadata.dataset_sha256,
            target_column=metadata.target_column,
            task_type=metadata.task_type,
            algorithm=metadata.algorithm,  # type: ignore[arg-type]
            algorithm_name=algo_name,
            train_rows=int(details["train_rows"]),
            test_rows=int(details["test_rows"]),
            feature_count=len(details["feature_columns"]),
            primary_metric_name=str(details["primary_metric_name"]),
            primary_metric_value=details.get("primary_metric_value"),
            training_duration_ms=int(details["training_duration_ms"]),
            artifact_size_bytes=metadata.artifact_size_bytes,
            created_at_utc=metadata.created_at_utc,
        )

    def _to_model_detail(self, metadata: StoredModelMetadata) -> TrainedModelDetail:
        """Convert StoredModelMetadata to TrainedModelDetail."""
        summary = self._to_model_summary(metadata)
        details = metadata.details
        return TrainedModelDetail(
            **summary.model_dump(),
            preprocessing=PreprocessingConfig.model_validate(details["preprocessing"]),
            hyperparameters=dict(details["hyperparameters"]),
            feature_columns=list(details["feature_columns"]),
            feature_schema=[
                FeatureSchema.model_validate(item) for item in details["feature_schema"]
            ],
            classification_metrics=(
                ClassificationMetrics.model_validate(details["classification_metrics"])
                if details.get("classification_metrics")
                else None
            ),
            regression_metrics=(
                RegressionMetrics.model_validate(details["regression_metrics"])
                if details.get("regression_metrics")
                else None
            ),
            feature_importance=FeatureImportanceResult.model_validate(
                details["feature_importance"]
            ),
            warnings=list(details.get("warnings", [])),
        )

    def train_model(
        self,
        metadata: StoredDatasetMetadata,
        csv_path: Path,
        *,
        target_column: str,
        algorithm: AlgorithmId,
        feature_columns: list[str] | None = None,
        task_type_override: TaskType | None = None,
        hyperparameters: dict[str, int | float | bool | str] | None = None,
        preprocessing: PreprocessingConfig | None = None,
        model_name: str | None = None,
    ) -> TrainedModelDetail:
        """Train, evaluate, and persist a Scikit-learn preprocessing + estimator pipeline."""
        store = self._require_model_store()
        prep_cfg = preprocessing or PreprocessingConfig()
        algo_spec = _ALL_ALGORITHMS[algorithm]

        inspection = self.inspect_target(
            metadata=metadata,
            csv_path=csv_path,
            target_column=target_column,
            task_type_override=task_type_override,
        )
        effective_task = inspection.effective_task_type
        if algo_spec.task_type != effective_task:
            raise NexusAIError(
                message=(
                    f"Algorithm '{algo_spec.name}' is for {algo_spec.task_type}, "
                    f"which does not match task type '{effective_task}'."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="TASK_ALGORITHM_MISMATCH",
            )

        schema_by_name = {feat.name: feat for feat in inspection.features}
        if feature_columns is not None:
            if len(set(feature_columns)) != len(feature_columns):
                raise NexusAIError(
                    message="Duplicate column names are not allowed in feature_columns.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="INVALID_FEATURE_SELECTION",
                )
            selected_schemas: list[FeatureSchema] = []
            for col in feature_columns:
                if col == target_column:
                    raise NexusAIError(
                        message="Target column cannot be included in feature_columns.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="INVALID_FEATURE_SELECTION",
                    )
                if col not in schema_by_name:
                    raise NexusAIError(
                        message=f"Feature column '{col}' was not found in dataset.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="FEATURE_NOT_FOUND",
                    )
                feat_schema = schema_by_name[col]
                if not feat_schema.is_supported:
                    raise NexusAIError(
                        message=(
                            f"Feature column '{col}' ({feat_schema.logical_type}) is not "
                            "supported by Phase 2 tabular estimators."
                        ),
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="UNSUPPORTED_FEATURE_TYPE",
                    )
                selected_schemas.append(feat_schema)
        else:
            selected_schemas = [feat for feat in inspection.features if feat.is_supported]

        selected_names = [feat.name for feat in selected_schemas]
        warnings = list(inspection.warnings)

        df = self.data_service.load_dataframe(csv_path, max_rows=self.max_train_rows)
        if inspection.target_logical_type == "numeric":
            usable_mask = df[target_column].replace([np.inf, -np.inf], np.nan).notna()
        else:
            usable_mask = df[target_column].notna()
        usable_df = df.loc[usable_mask].copy()

        X = self._prepare_feature_frame(usable_df, selected_schemas)
        y = self._prepare_target_series(
            usable_df[target_column], inspection.target_logical_type, effective_task
        )

        stratify_arg: pd.Series | None = None
        if effective_task == "classification" and prep_cfg.stratify:
            counts = y.value_counts()
            n_classes = int(len(counts))
            n_total = int(len(y))
            n_test = math.ceil(n_total * prep_cfg.test_size)
            n_train = n_total - n_test
            if int(counts.min()) >= 2 and n_test >= n_classes and n_train >= n_classes:
                stratify_arg = y
            else:
                warnings.append(
                    "Stratified split skipped because rare classes or split size do not allow every class in both train and test sets."
                )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=prep_cfg.test_size,
            random_state=prep_cfg.random_state,
            stratify=stratify_arg,
        )

        if len(X_train) < 2 or len(X_test) < 1:
            raise NexusAIError(
                message="Insufficient rows to create valid train and test splits.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INSUFFICIENT_ROWS",
            )
        if effective_task == "classification" and int(y_train.nunique()) < 2:
            raise NexusAIError(
                message="Training split contains fewer than 2 distinct target classes.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INSUFFICIENT_CLASSES",
            )

        validated_params = self._validate_hyperparameters(
            algo_spec, hyperparameters or {}, int(len(X_train))
        )

        numeric_features = [
            f.name for f in selected_schemas if f.logical_type == "numeric"
        ]
        categorical_features = [
            f.name for f in selected_schemas if f.logical_type != "numeric"
        ]

        preprocessor = self._build_preprocessor(
            numeric_features, categorical_features, prep_cfg
        )
        estimator = self._build_estimator(
            algorithm, validated_params, prep_cfg.random_state
        )
        pipeline = Pipeline(
            [("preprocessor", preprocessor), ("estimator", estimator)]
        )

        started = time.perf_counter()
        try:
            # Fit strictly on X_train / y_train to prevent test-set leakage.
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
        except Exception as exc:
            logger.exception("Training failed for %s: %s", algorithm, exc)
            raise NexusAIError(
                message=f"Model training failed: {exc}",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="TRAINING_FAILED",
            ) from exc
        duration_ms = max(0, int(round((time.perf_counter() - started) * 1000)))

        classification_metrics: ClassificationMetrics | None = None
        regression_metrics: RegressionMetrics | None = None
        if effective_task == "classification":
            classes = list(pipeline.classes_)
            class_labels = [str(c) for c in classes]
            cm = confusion_matrix(y_test, y_pred, labels=classes)
            acc = safe_float(accuracy_score(y_test, y_pred))
            prec = safe_float(
                precision_score(y_test, y_pred, average="weighted", zero_division=0)
            )
            rec = safe_float(
                recall_score(y_test, y_pred, average="weighted", zero_division=0)
            )
            f1 = safe_float(
                f1_score(y_test, y_pred, average="weighted", zero_division=0)
            )
            classification_metrics = ClassificationMetrics(
                accuracy=acc,
                precision_weighted=prec,
                recall_weighted=rec,
                f1_weighted=f1,
                class_labels=class_labels,
                confusion_matrix=[[int(cell) for cell in row] for row in cm.tolist()],
            )
            primary_metric_name = "accuracy"
            primary_metric_value = acc
        else:
            y_true_arr = np.asarray(y_test, dtype=float)
            y_pred_arr = np.asarray(y_pred, dtype=float)
            mae = safe_float(mean_absolute_error(y_true_arr, y_pred_arr))
            mse = safe_float(mean_squared_error(y_true_arr, y_pred_arr))
            rmse = safe_float(math.sqrt(mse)) if mse is not None else None
            r2 = safe_float(r2_score(y_true_arr, y_pred_arr))

            step = max(1, len(y_true_arr) // _MAX_CHART_POINTS)
            points: list[ActualVsPredictedPoint] = []
            for actual_v, pred_v in zip(y_true_arr[::step], y_pred_arr[::step]):
                a_safe = safe_float(actual_v)
                p_safe = safe_float(pred_v)
                if a_safe is not None and p_safe is not None:
                    points.append(
                        ActualVsPredictedPoint(
                            actual=a_safe,
                            predicted=p_safe,
                            residual=round(a_safe - p_safe, 6),
                        )
                    )
            regression_metrics = RegressionMetrics(
                mae=mae,
                mse=mse,
                rmse=rmse,
                r2=r2,
                actual_vs_predicted=points[:_MAX_CHART_POINTS],
            )
            primary_metric_name = "r2"
            primary_metric_value = r2

        feature_importance = self._extract_feature_importance(
            pipeline=pipeline,
            algo_spec=algo_spec,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            preprocessing=prep_cfg,
        )

        resolved_name = (
            model_name.strip()
            if model_name and model_name.strip()
            else f"{algo_spec.name} ({target_column})"
        )
        details: dict[str, Any] = {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "primary_metric_name": primary_metric_name,
            "primary_metric_value": primary_metric_value,
            "training_duration_ms": duration_ms,
            "preprocessing": prep_cfg.model_dump(),
            "hyperparameters": validated_params,
            "feature_columns": selected_names,
            "feature_schema": [feat.model_dump() for feat in selected_schemas],
            "classification_metrics": (
                classification_metrics.model_dump() if classification_metrics else None
            ),
            "regression_metrics": (
                regression_metrics.model_dump() if regression_metrics else None
            ),
            "feature_importance": feature_importance.model_dump(),
            "warnings": warnings,
        }

        stored = store.save_model(
            artifact=pipeline,
            model_name=resolved_name,
            dataset_id=metadata.dataset_id,
            dataset_filename=metadata.original_filename,
            dataset_sha256=metadata.sha256,
            target_column=target_column,
            task_type=effective_task,
            algorithm=algorithm,
            details=details,
        )
        return self._to_model_detail(stored)

    def list_models(self) -> ModelListResponse:
        """List all persisted trained models."""
        store = self._require_model_store()
        summaries = [self._to_model_summary(meta) for meta in store.list_models()]
        return ModelListResponse(models=summaries, total=len(summaries))

    def get_model(self, model_id: str) -> TrainedModelDetail:
        """Retrieve complete persisted details for a trained model."""
        store = self._require_model_store()
        return self._to_model_detail(store.get_metadata(model_id))

    def delete_model(self, model_id: str) -> None:
        """Delete a trained model artifact and metadata sidecar."""
        store = self._require_model_store()
        store.delete_model(model_id)

    def compare_models(self, model_ids: list[str]) -> ModelCompareResponse:
        """Compare two or more saved models after validating strict compatibility."""
        store = self._require_model_store()
        unique_ids = list(dict.fromkeys(model_ids))
        if len(unique_ids) < 2:
            raise NexusAIError(
                message="Select at least two distinct saved models to compare.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_COMPARISON_REQUEST",
            )

        details = [self._to_model_detail(store.get_metadata(mid)) for mid in unique_ids]
        ref = details[0]

        for candidate in details[1:]:
            mismatches: list[str] = []
            if candidate.dataset_sha256 != ref.dataset_sha256:
                mismatches.append("dataset content fingerprint")
            if candidate.target_column != ref.target_column:
                mismatches.append("target column")
            if candidate.task_type != ref.task_type:
                mismatches.append("task type")
            if candidate.preprocessing.test_size != ref.preprocessing.test_size:
                mismatches.append("test_size")
            if candidate.preprocessing.random_state != ref.preprocessing.random_state:
                mismatches.append("random_state")
            if candidate.preprocessing.stratify != ref.preprocessing.stratify:
                mismatches.append("stratify setting")

            if mismatches:
                raise NexusAIError(
                    message=(
                        f"Model '{candidate.model_name}' is incompatible with '{ref.model_name}': "
                        f"mismatched {', '.join(mismatches)}."
                    ),
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="INCOMPATIBLE_MODEL_COMPARISON",
                )

        if ref.task_type == "classification":
            ranking_metric = "f1_weighted"
            sorted_details = sorted(
                details,
                key=lambda m: (
                    m.classification_metrics.f1_weighted
                    if m.classification_metrics and m.classification_metrics.f1_weighted is not None
                    else -1.0,
                    m.classification_metrics.accuracy
                    if m.classification_metrics and m.classification_metrics.accuracy is not None
                    else -1.0,
                ),
                reverse=True,
            )
        else:
            ranking_metric = "r2"
            sorted_details = sorted(
                details,
                key=lambda m: (
                    m.regression_metrics.r2
                    if m.regression_metrics and m.regression_metrics.r2 is not None
                    else float("-inf"),
                    -(
                        m.regression_metrics.rmse
                        if m.regression_metrics and m.regression_metrics.rmse is not None
                        else float("inf")
                    ),
                ),
                reverse=True,
            )

        entries = [
            ComparedModelEntry(
                model_id=item.model_id,
                model_name=item.model_name,
                algorithm=item.algorithm,
                algorithm_name=item.algorithm_name,
                training_duration_ms=item.training_duration_ms,
                classification_metrics=item.classification_metrics,
                regression_metrics=item.regression_metrics,
                created_at_utc=item.created_at_utc,
            )
            for item in sorted_details
        ]

        return ModelCompareResponse(
            dataset_id=ref.dataset_id,
            dataset_filename=ref.dataset_filename,
            dataset_sha256=ref.dataset_sha256,
            target_column=ref.target_column,
            task_type=ref.task_type,
            test_size=ref.preprocessing.test_size,
            random_state=ref.preprocessing.random_state,
            stratify=ref.preprocessing.stratify,
            best_model_id=entries[0].model_id,
            ranking_metric=ranking_metric,
            models=entries,
        )

    def predict(self, model_id: str, records: list[dict[str, Any]]) -> PredictResponse:
        """Validate incoming feature records and run inference using the saved pipeline."""
        if not records or len(records) > _MAX_PREDICT_RECORDS:
            raise NexusAIError(
                message=f"Prediction requests must contain between 1 and {_MAX_PREDICT_RECORDS} records.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_PREDICTION_INPUT",
            )

        store = self._require_model_store()
        detail = self.get_model(model_id)
        pipeline: Pipeline = store.load_artifact(model_id)

        expected_cols = detail.feature_columns
        expected_set = set(expected_cols)
        schema_by_name = {feat.name: feat for feat in detail.feature_schema}

        normalized_rows: list[dict[str, Any]] = []
        for idx, record in enumerate(records):
            if not isinstance(record, dict):
                raise NexusAIError(
                    message=f"Record at index {idx} must be a JSON object.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="INVALID_PREDICTION_INPUT",
                )

            provided_keys = set(record.keys())
            missing = sorted(expected_set - provided_keys)
            unexpected = sorted(provided_keys - expected_set)
            if missing or unexpected:
                parts: list[str] = []
                if missing:
                    parts.append(f"missing field(s): {', '.join(missing)}")
                if unexpected:
                    parts.append(f"unexpected field(s): {', '.join(unexpected)}")
                raise NexusAIError(
                    message=f"Record {idx} schema mismatch ({'; '.join(parts)}).",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="INVALID_PREDICTION_INPUT",
                )

            row_dict: dict[str, Any] = {}
            for col_name in expected_cols:
                raw_val = record[col_name]
                feat_schema = schema_by_name[col_name]

                if raw_val is None:
                    row_dict[col_name] = np.nan
                    continue

                if feat_schema.logical_type == "numeric":
                    if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                        raise NexusAIError(
                            message=f"Record {idx} feature '{col_name}' must be a finite number or null.",
                            status_code=status.HTTP_400_BAD_REQUEST,
                            error_code="INVALID_PREDICTION_INPUT",
                        )
                    numeric_val = float(raw_val)
                    if not math.isfinite(numeric_val):
                        raise NexusAIError(
                            message=f"Record {idx} feature '{col_name}' cannot be NaN or infinity.",
                            status_code=status.HTTP_400_BAD_REQUEST,
                            error_code="INVALID_PREDICTION_INPUT",
                        )
                    row_dict[col_name] = numeric_val
                elif feat_schema.logical_type == "boolean":
                    if not isinstance(raw_val, (bool, str)):
                        raise NexusAIError(
                            message=f"Record {idx} feature '{col_name}' must be a boolean, string, or null.",
                            status_code=status.HTTP_400_BAD_REQUEST,
                            error_code="INVALID_PREDICTION_INPUT",
                        )
                    row_dict[col_name] = str(raw_val)
                else:
                    if isinstance(raw_val, (dict, list)):
                        raise NexusAIError(
                            message=f"Record {idx} feature '{col_name}' must be a scalar value or null.",
                            status_code=status.HTTP_400_BAD_REQUEST,
                            error_code="INVALID_PREDICTION_INPUT",
                        )
                    if isinstance(raw_val, float) and not math.isfinite(raw_val):
                        raise NexusAIError(
                            message=f"Record {idx} feature '{col_name}' cannot be NaN or infinity.",
                            status_code=status.HTTP_400_BAD_REQUEST,
                            error_code="INVALID_PREDICTION_INPUT",
                        )
                    row_dict[col_name] = str(raw_val)

            normalized_rows.append(row_dict)

        input_df = pd.DataFrame(normalized_rows, columns=expected_cols)
        for feat in detail.feature_schema:
            if feat.logical_type == "numeric":
                input_df[feat.name] = pd.to_numeric(input_df[feat.name], errors="coerce").astype(float)
            else:
                input_df[feat.name] = input_df[feat.name].astype(object)

        raw_preds = pipeline.predict(input_df)
        prob_matrix = (
            pipeline.predict_proba(input_df)
            if detail.task_type == "classification" and hasattr(pipeline, "predict_proba")
            else None
        )
        class_names = (
            [str(c) for c in pipeline.classes_]
            if prob_matrix is not None
            else []
        )

        results: list[PredictionRowResult] = []
        for idx, raw_pred in enumerate(raw_preds):
            safe_pred = safe_cell_value(raw_pred)
            if safe_pred is None:
                raise NexusAIError(
                    message="Model produced a non-finite prediction.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    error_code="PREDICTION_FAILED",
                )
            if isinstance(safe_pred, float) and detail.task_type == "regression":
                safe_pred = round(safe_pred, 6)

            probs_dict: dict[str, float] | None = None
            if prob_matrix is not None:
                probs_dict = {
                    label: round(float(prob_matrix[idx][col_i]), 6)
                    for col_i, label in enumerate(class_names)
                }

            results.append(
                PredictionRowResult(
                    index=idx,
                    prediction=safe_pred,
                    probabilities=probs_dict,
                )
            )

        return PredictResponse(
            model_id=detail.model_id,
            model_name=detail.model_name,
            task_type=detail.task_type,
            algorithm=detail.algorithm,
            prediction_count=len(results),
            results=results,
        )

