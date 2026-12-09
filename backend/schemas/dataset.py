"""Pydantic schemas for Data Intelligence dataset metadata, preview, and profiling."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

LogicalType = Literal["numeric", "categorical", "datetime", "boolean"]


class DatasetSummary(BaseModel):
    """Lightweight metadata describing an uploaded dataset."""

    dataset_id: str
    original_filename: str
    size_bytes: int = Field(ge=1)
    created_at_utc: datetime


class DatasetListResponse(BaseModel):
    """Response schema for listing stored datasets."""

    datasets: list[DatasetSummary]
    total: int = Field(ge=0)


class DatasetPreviewResponse(BaseModel):
    """First N rows of a dataset formatted for JSON-safe table rendering."""

    dataset_id: str
    original_filename: str
    columns: list[str]
    rows: list[dict[str, Any]]
    returned_rows: int = Field(ge=0)
    total_rows: int = Field(ge=0)


class NumericStats(BaseModel):
    """Summary statistics for a numeric column."""

    mean: float | None = None
    median: float | None = None
    std: float | None = None
    min: float | None = None
    q25: float | None = None
    q75: float | None = None
    max: float | None = None


class CategoryValueCount(BaseModel):
    """Frequency entry for a categorical or boolean column value."""

    value: str
    count: int = Field(ge=0)
    percentage: float = Field(ge=0.0, le=100.0)


class ChartSeries(BaseModel):
    """Chart.js-ready binned histogram or categorical bar chart data."""

    chart_type: Literal["histogram", "bar"]
    labels: list[str]
    counts: list[int]


class ColumnProfile(BaseModel):
    """Complete schema, missingness, statistical, and chart profile for one column."""

    name: str
    pandas_dtype: str
    logical_type: LogicalType
    non_null_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    missing_percentage: float = Field(ge=0.0, le=100.0)
    unique_count: int = Field(ge=0)
    numeric_stats: NumericStats | None = None
    top_values: list[CategoryValueCount] = Field(default_factory=list)
    chart: ChartSeries | None = None


class MissingValueOverview(BaseModel):
    """Dataset-wide missing value metrics and Chart.js-ready per-column breakdown."""

    total_cells: int = Field(ge=0)
    total_missing_cells: int = Field(ge=0)
    overall_missing_percentage: float = Field(ge=0.0, le=100.0)
    labels: list[str]
    missing_counts: list[int]
    missing_percentages: list[float]


class LogicalTypeBreakdown(BaseModel):
    """Count of columns grouped by logical data type."""

    labels: list[str]
    counts: list[int]


class DatasetProfileResponse(BaseModel):
    """Full Data Intelligence profiling report for a CSV dataset."""

    dataset_id: str
    original_filename: str
    row_count: int = Field(ge=0)
    column_count: int = Field(ge=0)
    duplicate_row_count: int = Field(ge=0)
    memory_usage_bytes: int = Field(ge=0)
    missing_overview: MissingValueOverview
    type_breakdown: LogicalTypeBreakdown
    columns: list[ColumnProfile]

