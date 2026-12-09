"""Integration tests for /api/v1/ml REST endpoints."""

import time
from uuid import UUID, uuid4

from fastapi import status
from fastapi.testclient import TestClient


def _upload_sample_dataset(
    client: TestClient, filename: str, csv_body: bytes
) -> str:
    resp = client.post(
        "/api/v1/datasets",
        files={"file": (filename, csv_body, "text/csv")},
    )
    assert resp.status_code == status.HTTP_201_CREATED
    return resp.json()["dataset_id"]


def _classification_csv() -> bytes:
    lines = ["age,city,is_member,churn"]
    for i in range(24):
        age = "" if i == 3 else str(22 + i * 2)
        city = "NYC" if i % 3 == 0 else ("LA" if i % 3 == 1 else "SF")
        member = "true" if i >= 12 else "false"
        churn = "yes" if (i >= 14 or i % 5 == 0) else "no"
        lines.append(f"{age},{city},{member},{churn}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _regression_csv() -> bytes:
    lines = ["sqft,neighborhood,price"]
    for i in range(24):
        hood = "north" if i % 2 == 0 else "south"
        price = 120_000.0 + i * 3500.0 + (10_000.0 if hood == "north" else 0.0)
        lines.append(f"{900 + i * 40},{hood},{price:.2f}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def test_get_ml_algorithms_returns_catalog(client: TestClient) -> None:
    resp = client.get("/api/v1/ml/algorithms")
    assert resp.status_code == status.HTTP_200_OK
    payload = resp.json()

    assert len(payload["classification"]) == 4
    assert len(payload["regression"]) == 3
    cls_ids = {item["id"] for item in payload["classification"]}
    reg_ids = {item["id"] for item in payload["regression"]}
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


def test_inspect_target_auto_detection_and_override(client: TestClient) -> None:
    dataset_id = _upload_sample_dataset(client, "churn.csv", _classification_csv())

    resp = client.post(
        "/api/v1/ml/inspect-target",
        json={"dataset_id": dataset_id, "target_column": "churn"},
    )
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert data["suggested_task_type"] == "classification"
    assert data["effective_task_type"] == "classification"
    assert data["class_labels"] == ["no", "yes"]
    assert {f["name"] for f in data["features"]} == {"age", "city", "is_member"}

    # Ambiguous numeric column (0/1) allows manual override to regression
    binary_csv = "x,flag\n" + "\n".join(f"{i},{i % 2}" for i in range(16)) + "\n"
    bin_id = _upload_sample_dataset(client, "binary.csv", binary_csv.encode("utf-8"))
    override_resp = client.post(
        "/api/v1/ml/inspect-target",
        json={
            "dataset_id": bin_id,
            "target_column": "flag",
            "task_type_override": "regression",
        },
    )
    assert override_resp.status_code == status.HTTP_200_OK
    override_data = override_resp.json()
    assert override_data["suggested_task_type"] == "classification"
    assert override_data["effective_task_type"] == "regression"
    assert override_data["is_manual_override"] is True
    assert override_data["is_ambiguous"] is True


def test_classification_train_list_detail_predict_and_delete_flow(
    client: TestClient,
) -> None:
    dataset_id = _upload_sample_dataset(client, "churn.csv", _classification_csv())

    train_resp = client.post(
        "/api/v1/ml/train",
        json={
            "dataset_id": dataset_id,
            "target_column": "churn",
            "algorithm": "random_forest_classifier",
            "model_name": "Churn RF v1",
            "hyperparameters": {"n_estimators": 20, "max_depth": 5},
        },
    )
    assert train_resp.status_code == status.HTTP_201_CREATED
    trained = train_resp.json()
    UUID(trained["model_id"])
    assert trained["model_name"] == "Churn RF v1"
    assert trained["task_type"] == "classification"
    assert trained["classification_metrics"] is not None
    assert trained["regression_metrics"] is None
    assert trained["feature_importance"]["available"] is True
    assert "models" not in str(trained).lower() or "random_forest_classifier" in str(trained)

    model_id = trained["model_id"]

    # List models
    list_resp = client.get("/api/v1/ml/models")
    assert list_resp.status_code == status.HTTP_200_OK
    assert list_resp.json()["total"] == 1
    assert list_resp.json()["models"][0]["model_id"] == model_id

    # Retrieve model detail
    detail_resp = client.get(f"/api/v1/ml/models/{model_id}")
    assert detail_resp.status_code == status.HTTP_200_OK
    assert detail_resp.json()["model_id"] == model_id

    # Single prediction (with unseen category 'Austin')
    single_pred = client.post(
        f"/api/v1/ml/models/{model_id}/predict",
        json={"records": [{"age": 35, "city": "Austin", "is_member": True}]},
    )
    assert single_pred.status_code == status.HTTP_200_OK
    single_data = single_pred.json()
    assert single_data["prediction_count"] == 1
    assert single_data["results"][0]["prediction"] in {"yes", "no"}
    assert set(single_data["results"][0]["probabilities"].keys()) == {"no", "yes"}

    # Batch prediction (including missing numeric null)
    batch_pred = client.post(
        f"/api/v1/ml/models/{model_id}/predict",
        json={
            "records": [
                {"age": 28, "city": "NYC", "is_member": False},
                {"age": None, "city": "SF", "is_member": True},
            ]
        },
    )
    assert batch_pred.status_code == status.HTTP_200_OK
    assert batch_pred.json()["prediction_count"] == 2

    # Delete model
    del_resp = client.delete(f"/api/v1/ml/models/{model_id}")
    assert del_resp.status_code == status.HTTP_200_OK
    assert del_resp.json() == {"status": "deleted", "model_id": model_id}

    assert client.get(f"/api/v1/ml/models/{model_id}").status_code == status.HTTP_404_NOT_FOUND
    assert client.get("/api/v1/ml/models").json()["total"] == 0


def test_regression_train_and_compare_models(client: TestClient) -> None:
    dataset_id = _upload_sample_dataset(client, "homes.csv", _regression_csv())

    m1 = client.post(
        "/api/v1/ml/train",
        json={
            "dataset_id": dataset_id,
            "target_column": "price",
            "algorithm": "linear_regression",
            "model_name": "Homes Linear",
        },
    )
    assert m1.status_code == status.HTTP_201_CREATED
    m1_data = m1.json()
    assert m1_data["task_type"] == "regression"
    assert m1_data["regression_metrics"]["r2"] is not None
    assert len(m1_data["regression_metrics"]["actual_vs_predicted"]) > 0

    time.sleep(0.02)
    m2 = client.post(
        "/api/v1/ml/train",
        json={
            "dataset_id": dataset_id,
            "target_column": "price",
            "algorithm": "random_forest_regressor",
            "model_name": "Homes RF",
            "hyperparameters": {"n_estimators": 20},
        },
    )
    assert m2.status_code == status.HTTP_201_CREATED
    m2_data = m2.json()

    # Compatible comparison
    cmp_resp = client.post(
        "/api/v1/ml/compare",
        json={"model_ids": [m1_data["model_id"], m2_data["model_id"]]},
    )
    assert cmp_resp.status_code == status.HTTP_200_OK
    cmp_data = cmp_resp.json()
    assert cmp_data["ranking_metric"] == "r2"
    assert len(cmp_data["models"]) == 2
    assert cmp_data["best_model_id"] in {m1_data["model_id"], m2_data["model_id"]}

    # Incompatible split comparison rejected
    m3 = client.post(
        "/api/v1/ml/train",
        json={
            "dataset_id": dataset_id,
            "target_column": "price",
            "algorithm": "decision_tree_regressor",
            "preprocessing": {"test_size": 0.3, "random_state": 42},
        },
    )
    assert m3.status_code == status.HTTP_201_CREATED

    bad_cmp = client.post(
        "/api/v1/ml/compare",
        json={"model_ids": [m1_data["model_id"], m3.json()["model_id"]]},
    )
    assert bad_cmp.status_code == status.HTTP_400_BAD_REQUEST
    assert bad_cmp.json()["error"]["code"] == "INCOMPATIBLE_MODEL_COMPARISON"


def test_ml_endpoints_return_structured_errors_without_leaking_paths(
    client: TestClient,
) -> None:
    missing_ds = str(uuid4())
    for endpoint, body in (
        ("/api/v1/ml/inspect-target", {"dataset_id": missing_ds, "target_column": "y"}),
        (
            "/api/v1/ml/train",
            {
                "dataset_id": missing_ds,
                "target_column": "y",
                "algorithm": "logistic_regression",
            },
        ),
    ):
        resp = client.post(endpoint, json=body)
        assert resp.status_code == status.HTTP_404_NOT_FOUND
        err = resp.json()["error"]
        assert err["code"] == "DATASET_NOT_FOUND"
        assert "tmp" not in err["message"].lower()
        assert "\\" not in err["message"]

    dataset_id = _upload_sample_dataset(client, "churn.csv", _classification_csv())

    # Invalid target
    bad_target = client.post(
        "/api/v1/ml/inspect-target",
        json={"dataset_id": dataset_id, "target_column": "missing_col"},
    )
    assert bad_target.status_code == status.HTTP_400_BAD_REQUEST
    assert bad_target.json()["error"]["code"] == "TARGET_NOT_FOUND"

    # Task / algorithm mismatch
    mismatch = client.post(
        "/api/v1/ml/train",
        json={
            "dataset_id": dataset_id,
            "target_column": "churn",
            "algorithm": "linear_regression",
        },
    )
    assert mismatch.status_code == status.HTTP_400_BAD_REQUEST
    assert mismatch.json()["error"]["code"] == "TASK_ALGORITHM_MISMATCH"

    # Invalid hyperparameters
    bad_hp = client.post(
        "/api/v1/ml/train",
        json={
            "dataset_id": dataset_id,
            "target_column": "churn",
            "algorithm": "random_forest_classifier",
            "hyperparameters": {"n_estimators": 9999},
        },
    )
    assert bad_hp.status_code == status.HTTP_400_BAD_REQUEST
    assert bad_hp.json()["error"]["code"] == "INVALID_HYPERPARAMETERS"

    # Invalid & missing model IDs
    for bad_model_id in ("not-a-uuid", "..secret"):
        assert client.get(f"/api/v1/ml/models/{bad_model_id}").status_code == status.HTTP_400_BAD_REQUEST
        assert (
            client.post(
                f"/api/v1/ml/models/{bad_model_id}/predict",
                json={"records": [{"a": 1}]},
            ).status_code
            == status.HTTP_400_BAD_REQUEST
        )
        assert client.delete(f"/api/v1/ml/models/{bad_model_id}").status_code == status.HTTP_400_BAD_REQUEST

    missing_model_id = str(uuid4())
    assert client.get(f"/api/v1/ml/models/{missing_model_id}").status_code == status.HTTP_404_NOT_FOUND
    assert client.delete(f"/api/v1/ml/models/{missing_model_id}").status_code == status.HTTP_404_NOT_FOUND

    # Invalid prediction payload (empty records -> Pydantic 422)
    empty_pred = client.post(
        f"/api/v1/ml/models/{missing_model_id}/predict",
        json={"records": []},
    )
    assert empty_pred.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert empty_pred.json()["error"]["code"] == "VALIDATION_ERROR"


def test_health_reports_machine_learning_active(
    client: TestClient,
) -> None:
    health = client.get("/api/v1/health").json()
    ml_mod = next(m for m in health["modules"] if m["id"] == "machine-learning")
    assert ml_mod["status"] == "active"

