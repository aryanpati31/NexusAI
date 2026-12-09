"""Pandas and NumPy data profiling service for CSV datasets."""

import csv
from datetime import datetime
import logging
import math
from pathlib import Path
import re
from typing import Any

from fastapi import status
import numpy as np
import pandas as pd

from backend.core.exceptions import NexusAIError
from backend.schemas.dataset import (
    CategoryValueCount,
    ChartSeries,
    ColumnProfile,
    DatasetPreviewResponse,
    DatasetProfileResponse,
    LogicalType,
    LogicalTypeBreakdown,
    MissingValueOverview,
    NumericStats,
)
from backend.storage.file_store import StoredDatasetMetadata

logger = logging.getLogger("nexusai.services.data_intelligence")

_DATE_HINT_RE = re.compile(r"[-/:T]")
_TOP_VALUES_LIMIT = 10
_HISTOGRAM_MAX_BINS = 10


def safe_float(value: Any) -> float | None:
    """Convert scalar to a finite float, turning NaN/NaT/Inf into None."""
    if value is None or pd.isna(value):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return round(numeric, 6)


_safe_float = safe_float


def safe_cell_value(value: Any) -> str | int | float | bool | None:
    """Convert a DataFrame cell into a strictly JSON-safe primitive."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return str(value)


_safe_cell_value = safe_cell_value


def detect_logical_type(series: pd.Series) -> LogicalType:
    """Classify a Pandas Series into numeric, boolean, datetime, or categorical."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    non_null = series.dropna()
    if non_null.empty:
        return "categorical"

    sample = non_null.astype(str).head(50)
    # Require explicit date/time separators so pure integers are not misclassified.
    if sample.str.contains(_DATE_HINT_RE, regex=True).all():
        parsed = pd.to_datetime(sample, format="mixed", errors="coerce")
        if parsed.notna().mean() >= 0.9:
            return "datetime"

    return "categorical"


_detect_logical_type = detect_logical_type


def _compute_numeric_stats(series: pd.Series) -> tuple[NumericStats, ChartSeries | None]:
    """Compute finite summary statistics and histogram bins for a numeric column."""
    finite_values = series.replace([np.inf, -np.inf], np.nan).dropna()
    if finite_values.empty:
        return NumericStats(), None

    stats = NumericStats(
        mean=_safe_float(finite_values.mean()),
        median=_safe_float(finite_values.median()),
        std=_safe_float(finite_values.std(ddof=1)),
        min=_safe_float(finite_values.min()),
        q25=_safe_float(finite_values.quantile(0.25)),
        q75=_safe_float(finite_values.quantile(0.75)),
        max=_safe_float(finite_values.max()),
    )

    arr = finite_values.to_numpy(dtype=float)
    unique_count = int(finite_values.nunique())
    if unique_count <= 1:
        label = f"{arr[0]:.4g}"
        return stats, ChartSeries(
            chart_type="histogram",
            labels=[label],
            counts=[int(arr.size)],
        )

    bin_count = min(_HISTOGRAM_MAX_BINS, unique_count)
    counts, edges = np.histogram(arr, bins=bin_count)
    labels = [
        f"{edges[idx]:.4g} – {edges[idx + 1]:.4g}"
        for idx in range(len(counts))
    ]
    return stats, ChartSeries(
        chart_type="histogram",
        labels=labels,
        counts=[int(c) for c in counts],
    )


def _compute_categorical_stats(
    series: pd.Series, row_count: int
) -> tuple[list[CategoryValueCount], ChartSeries | None]:
    """Compute top-10 frequencies and a bar chart series for categorical/boolean columns."""
    non_null = series.dropna()
    if non_null.empty:
        return [], None

    value_counts = non_null.astype(str).value_counts().head(_TOP_VALUES_LIMIT)
    top_values: list[CategoryValueCount] = []
    labels: list[str] = []
    counts: list[int] = []

    for val, count in value_counts.items():
        int_count = int(count)
        pct = round((int_count / row_count) * 100.0, 2) if row_count > 0 else 0.0
        label = str(val)
        top_values.append(
            CategoryValueCount(value=label, count=int_count, percentage=pct)
        )
        labels.append(label)
        counts.append(int_count)

    return top_values, ChartSeries(chart_type="bar", labels=labels, counts=counts)


class DataIntelligenceService:
    """Provides safe CSV ingestion, preview extraction, and statistical profiling."""

    def __init__(
        self,
        preview_row_limit: int = 10,
        max_profile_rows: int = 100_000,
        max_profile_columns: int = 200,
    ) -> None:
        self.preview_row_limit = preview_row_limit
        self.max_profile_rows = max_profile_rows
        self.max_profile_columns = max_profile_columns

    def _read_csv_with_limits(
        self,
        csv_path: Path,
        row_limit: int | None = None,
        max_rows_override: int | None = None,
    ) -> pd.DataFrame:
        """Read a CSV safely while enforcing configured column and row bounds."""
        encodings = ("utf-8-sig", "latin-1")
        last_decode_error: Exception | None = None
        effective_max_rows = (
            max_rows_override if max_rows_override is not None else self.max_profile_rows
        )

        for encoding in encodings:
            try:
                # Inspect header width first to block wide payloads before reading all rows.
                header_df = pd.read_csv(
                    csv_path,
                    encoding=encoding,
                    nrows=0,
                    on_bad_lines="error",
                )
                if len(header_df.columns) == 0:
                    raise NexusAIError(
                        message="CSV file contains no columns.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="EMPTY_DATASET",
                    )
                if len(header_df.columns) > self.max_profile_columns:
                    raise NexusAIError(
                        message=(
                            f"Dataset has {len(header_df.columns)} columns, exceeding the "
                            f"limit of {self.max_profile_columns}."
                        ),
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="COLUMN_LIMIT_EXCEEDED",
                    )

                nrows_to_read = (
                    row_limit if row_limit is not None else effective_max_rows + 1
                )
                df = pd.read_csv(
                    csv_path,
                    encoding=encoding,
                    nrows=nrows_to_read,
                    low_memory=False,
                    on_bad_lines="error",
                )

                if row_limit is None and len(df) > effective_max_rows:
                    raise NexusAIError(
                        message=(
                            f"Dataset exceeds the maximum allowed limit of "
                            f"{effective_max_rows} rows."
                        ),
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="ROW_LIMIT_EXCEEDED",
                    )

                df.columns = [str(col) for col in df.columns]
                return df
            except UnicodeDecodeError as exc:
                last_decode_error = exc
                continue
            except NexusAIError:
                raise
            except pd.errors.EmptyDataError as exc:
                raise NexusAIError(
                    message="CSV file is empty or has no readable columns.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="EMPTY_DATASET",
                ) from exc
            except (pd.errors.ParserError, csv.Error, ValueError) as exc:
                raise NexusAIError(
                    message=f"Malformed CSV file: {exc}",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="INVALID_CSV_FILE",
                ) from exc

        raise NexusAIError(
            message="CSV file could not be decoded as UTF-8 or Latin-1 text.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_CSV_ENCODING",
        ) from last_decode_error

    def load_dataframe(
        self, csv_path: Path, max_rows: int | None = None
    ) -> pd.DataFrame:
        """Load a validated CSV DataFrame using shared parsing and size guardrails."""
        return self._read_csv_with_limits(csv_path, max_rows_override=max_rows)

    def validate_csv(self, csv_path: Path) -> None:
        """Validate that a stored CSV is parseable and within profiling limits."""
        self._read_csv_with_limits(csv_path)

    def get_preview(
        self, metadata: StoredDatasetMetadata, csv_path: Path
    ) -> DatasetPreviewResponse:
        """Return the first N rows of the CSV as JSON-safe dictionaries."""
        df = self._read_csv_with_limits(csv_path)
        preview_df = df.head(self.preview_row_limit)
        columns = list(preview_df.columns)

        rows: list[dict[str, Any]] = []
        for record in preview_df.to_dict(orient="records"):
            rows.append(
                {str(col): _safe_cell_value(record[col]) for col in columns}
            )

        return DatasetPreviewResponse(
            dataset_id=metadata.dataset_id,
            original_filename=metadata.original_filename,
            columns=columns,
            rows=rows,
            returned_rows=len(rows),
            total_rows=int(len(df)),
        )

    def profile_dataset(
        self, metadata: StoredDatasetMetadata, csv_path: Path
    ) -> DatasetProfileResponse:
        """Compute schema, missingness, statistics, and chart payloads for a CSV."""
        df = self._read_csv_with_limits(csv_path)
        row_count = int(len(df))
        column_count = int(len(df.columns))
        duplicate_row_count = int(df.duplicated().sum()) if row_count > 0 else 0
        memory_usage_bytes = int(df.memory_usage(deep=True).sum())

        column_profiles: list[ColumnProfile] = []
        missing_labels: list[str] = []
        missing_counts: list[int] = []
        missing_percentages: list[float] = []
        type_counts: dict[LogicalType, int] = {
            "numeric": 0,
            "categorical": 0,
            "datetime": 0,
            "boolean": 0,
        }

        for col_name in df.columns:
            series = df[col_name]
            missing_count = int(series.isna().sum())
            non_null_count = row_count - missing_count
            missing_pct = (
                round((missing_count / row_count) * 100.0, 2)
                if row_count > 0
                else 0.0
            )
            unique_count = int(series.nunique(dropna=True))
            logical_type = _detect_logical_type(series)
            type_counts[logical_type] += 1

            numeric_stats: NumericStats | None = None
            top_values: list[CategoryValueCount] = []
            chart: ChartSeries | None = None

            if logical_type == "numeric":
                numeric_stats, chart = _compute_numeric_stats(series)
            elif logical_type in ("categorical", "boolean", "datetime"):
                top_values, chart = _compute_categorical_stats(series, row_count)

            column_profiles.append(
                ColumnProfile(
                    name=col_name,
                    pandas_dtype=str(series.dtype),
                    logical_type=logical_type,
                    non_null_count=non_null_count,
                    missing_count=missing_count,
                    missing_percentage=missing_pct,
                    unique_count=unique_count,
                    numeric_stats=numeric_stats,
                    top_values=top_values,
                    chart=chart,
                )
            )
            missing_labels.append(col_name)
            missing_counts.append(missing_count)
            missing_percentages.append(missing_pct)

        total_cells = row_count * column_count
        total_missing_cells = sum(missing_counts)
        overall_missing_pct = (
            round((total_missing_cells / total_cells) * 100.0, 2)
            if total_cells > 0
            else 0.0
        )

        non_zero_types = {k: v for k, v in type_counts.items() if v > 0}
        logger.info(
            "Profiled dataset %s (%d rows x %d cols)",
            metadata.dataset_id,
            row_count,
            column_count,
        )

        return DatasetProfileResponse(
            dataset_id=metadata.dataset_id,
            original_filename=metadata.original_filename,
            row_count=row_count,
            column_count=column_count,
            duplicate_row_count=duplicate_row_count,
            memory_usage_bytes=memory_usage_bytes,
            missing_overview=MissingValueOverview(
                total_cells=total_cells,
                total_missing_cells=total_missing_cells,
                overall_missing_percentage=overall_missing_pct,
                labels=missing_labels,
                missing_counts=missing_counts,
                missing_percentages=missing_percentages,
            ),
            type_breakdown=LogicalTypeBreakdown(
                labels=list(non_zero_types.keys()),
                counts=list(non_zero_types.values()),
            ),
            columns=column_profiles,
        )
