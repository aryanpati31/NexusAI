"""Unit tests for DataIntelligenceService and dataset Pydantic schemas."""

import io
import json
from pathlib import Path

from fastapi import status
import pytest

from backend.core.exceptions import NexusAIError
from backend.services.data_intelligence import DataIntelligenceService
from backend.storage import LocalDatasetStore, StoredDatasetMetadata


@pytest.fixture
def store(tmp_path: Path) -> LocalDatasetStore:
    """Provide an isolated LocalDatasetStore inside pytest tmp_path."""
    return LocalDatasetStore(uploads_dir=tmp_path / "uploads")


@pytest.fixture
def profiler() -> DataIntelligenceService:
    """Provide a DataIntelligenceService with default Phase 1 limits."""
    return DataIntelligenceService(
        preview_row_limit=10,
        max_profile_rows=100,
        max_profile_columns=20,
    )


def _save_csv(
    store: LocalDatasetStore, filename: str, content: str
) -> tuple[StoredDatasetMetadata, Path]:
    metadata = store.save_upload(filename, io.BytesIO(content.encode("utf-8")))
    return metadata, store.get_dataset_path(metadata.dataset_id)


def test_profile_numeric_categorical_datetime_and_boolean_columns(
    store: LocalDatasetStore, profiler: DataIntelligenceService
) -> None:
    csv_text = (
        "id,score,category,created_at,is_active\n"
        "1,10.0,alpha,2026-01-01,true\n"
        "2,20.0,beta,2026-01-02,false\n"
        "3,30.0,alpha,2026-01-03,true\n"
        "4,40.0,gamma,2026-01-04,true\n"
        "5,40.0,alpha,2026-01-05,false\n"
    )
    meta, path = _save_csv(store, "metrics.csv", csv_text)

    profile = profiler.profile_dataset(meta, path)
    assert profile.row_count == 5
    assert profile.column_count == 5
    assert profile.duplicate_row_count == 0
    assert profile.memory_usage_bytes > 0

    by_name = {col.name: col for col in profile.columns}
    assert by_name["score"].logical_type == "numeric"
    assert by_name["score"].numeric_stats is not None
    assert by_name["score"].numeric_stats.mean == pytest.approx(28.0)
    assert by_name["score"].numeric_stats.median == pytest.approx(30.0)
    assert by_name["score"].numeric_stats.min == pytest.approx(10.0)
    assert by_name["score"].numeric_stats.q25 == pytest.approx(20.0)
    assert by_name["score"].numeric_stats.q75 == pytest.approx(40.0)
    assert by_name["score"].numeric_stats.max == pytest.approx(40.0)
    assert by_name["score"].numeric_stats.std is not None
    assert by_name["score"].chart is not None
    assert by_name["score"].chart.chart_type == "histogram"
    assert sum(by_name["score"].chart.counts) == 5

    assert by_name["category"].logical_type == "categorical"
    assert by_name["category"].top_values[0].value == "alpha"
    assert by_name["category"].top_values[0].count == 3
    assert by_name["category"].top_values[0].percentage == pytest.approx(60.0)
    assert by_name["category"].chart is not None
    assert by_name["category"].chart.chart_type == "bar"

    assert by_name["created_at"].logical_type == "datetime"
    assert by_name["is_active"].logical_type == "boolean"
    assert set(profile.type_breakdown.labels) == {
        "numeric",
        "categorical",
        "datetime",
        "boolean",
    }


def test_categorical_top_values_capped_at_ten(
    store: LocalDatasetStore, profiler: DataIntelligenceService
) -> None:
    rows = ["label"] + [f"cat_{idx}" for idx in range(15)]
    meta, path = _save_csv(store, "many_cats.csv", "\n".join(rows) + "\n")

    profile = profiler.profile_dataset(meta, path)
    col = profile.columns[0]
    assert col.unique_count == 15
    assert len(col.top_values) == 10
    assert col.chart is not None
    assert len(col.chart.labels) == 10


def test_missing_values_and_duplicate_rows_analysis(
    store: LocalDatasetStore, profiler: DataIntelligenceService
) -> None:
    csv_text = (
        "city,amount\n"
        "NYC,100\n"
        "NYC,100\n"
        ",200\n"
        "LA,\n"
    )
    meta, path = _save_csv(store, "missing_dups.csv", csv_text)

    profile = profiler.profile_dataset(meta, path)
    assert profile.row_count == 4
    assert profile.duplicate_row_count == 1
    assert profile.missing_overview.total_cells == 8
    assert profile.missing_overview.total_missing_cells == 2
    assert profile.missing_overview.overall_missing_percentage == pytest.approx(25.0)
    assert profile.missing_overview.labels == ["city", "amount"]
    assert profile.missing_overview.missing_counts == [1, 1]
    assert profile.missing_overview.missing_percentages == [25.0, 25.0]


def test_preview_returns_first_ten_rows_only(
    store: LocalDatasetStore, profiler: DataIntelligenceService
) -> None:
    rows = ["idx,val"] + [f"{i},{i * 2}" for i in range(15)]
    meta, path = _save_csv(store, "fifteen.csv", "\n".join(rows) + "\n")

    preview = profiler.get_preview(meta, path)
    assert preview.columns == ["idx", "val"]
    assert preview.returned_rows == 10
    assert preview.total_rows == 15
    assert preview.rows[0] == {"idx": 0, "val": 0}
    assert preview.rows[-1] == {"idx": 9, "val": 18}


def test_mixed_types_and_nan_inf_serialize_to_valid_json(
    store: LocalDatasetStore, profiler: DataIntelligenceService
) -> None:
    csv_text = (
        "num_with_inf,mixed_col,all_null\n"
        "10.0,100,\n"
        "inf,hello,\n"
        "-inf,200,\n"
        "nan,,\n"
        "20.0,world,\n"
    )
    meta, path = _save_csv(store, "edge_values.csv", csv_text)

    preview = profiler.get_preview(meta, path)
    preview_json = json.loads(preview.model_dump_json())
    assert preview_json["rows"][1]["num_with_inf"] is None
    assert preview_json["rows"][2]["num_with_inf"] is None
    assert preview_json["rows"][3]["num_with_inf"] is None

    profile = profiler.profile_dataset(meta, path)
    profile_json = json.loads(profile.model_dump_json())
    by_name = {col["name"]: col for col in profile_json["columns"]}

    # Finite values are 10.0 and 20.0 -> mean 15.0
    assert by_name["num_with_inf"]["logical_type"] == "numeric"
    assert by_name["num_with_inf"]["numeric_stats"]["mean"] == pytest.approx(15.0)
    assert by_name["mixed_col"]["logical_type"] == "categorical"
    assert by_name["all_null"]["missing_percentage"] == pytest.approx(100.0)
    assert by_name["all_null"]["numeric_stats"] == {
        "mean": None,
        "median": None,
        "std": None,
        "min": None,
        "q25": None,
        "q75": None,
        "max": None,
    }


def test_empty_datasets_whitespace_and_header_only(
    store: LocalDatasetStore, profiler: DataIntelligenceService
) -> None:
    # Whitespace-only CSV has no columns -> raises EMPTY_DATASET
    ws_meta, ws_path = _save_csv(store, "whitespace.csv", "   \n  \n")
    with pytest.raises(NexusAIError) as exc_info:
        profiler.profile_dataset(ws_meta, ws_path)
    assert exc_info.value.status_code == status.HTTP_400_BAD_REQUEST
    assert exc_info.value.error_code == "EMPTY_DATASET"

    # Header-only CSV has 0 rows -> profiles cleanly without divide-by-zero
    hdr_meta, hdr_path = _save_csv(store, "headers_only.csv", "a,b\n")
    profile = profiler.profile_dataset(hdr_meta, hdr_path)
    assert profile.row_count == 0
    assert profile.column_count == 2
    assert profile.missing_overview.overall_missing_percentage == 0.0

    preview = profiler.get_preview(hdr_meta, hdr_path)
    assert preview.columns == ["a", "b"]
    assert preview.returned_rows == 0
    assert preview.rows == []


def test_enforces_max_profile_rows_and_columns(store: LocalDatasetStore) -> None:
    strict_profiler = DataIntelligenceService(
        preview_row_limit=10,
        max_profile_rows=5,
        max_profile_columns=3,
    )

    too_many_rows = "a,b\n" + ("1,2\n" * 6)
    row_meta, row_path = _save_csv(store, "too_many_rows.csv", too_many_rows)
    with pytest.raises(NexusAIError) as row_exc:
        strict_profiler.profile_dataset(row_meta, row_path)
    assert row_exc.value.status_code == status.HTTP_400_BAD_REQUEST
    assert row_exc.value.error_code == "ROW_LIMIT_EXCEEDED"

    too_many_cols = "c1,c2,c3,c4\n1,2,3,4\n"
    col_meta, col_path = _save_csv(store, "too_many_cols.csv", too_many_cols)
    with pytest.raises(NexusAIError) as col_exc:
        strict_profiler.profile_dataset(col_meta, col_path)
    assert col_exc.value.status_code == status.HTTP_400_BAD_REQUEST
    assert col_exc.value.error_code == "COLUMN_LIMIT_EXCEEDED"


def test_malformed_csv_raises_invalid_csv_file(
    store: LocalDatasetStore, profiler: DataIntelligenceService
) -> None:
    malformed = 'a,b\n1,2\n3,4,5,6\n"unclosed'
    meta, path = _save_csv(store, "broken.csv", malformed)

    with pytest.raises(NexusAIError) as exc_info:
        profiler.validate_csv(path)
    assert exc_info.value.status_code == status.HTTP_400_BAD_REQUEST
    assert exc_info.value.error_code == "INVALID_CSV_FILE"

