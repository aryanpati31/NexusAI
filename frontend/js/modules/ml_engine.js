/**
 * Machine Learning Engine Workspace (Phase 2):
 * Dataset/target selection, task detection, preprocessing, training, evaluation, comparison, and prediction.
 */

import {
  compareMlModels,
  deleteMlModel,
  fetchDatasetPreview,
  fetchMlAlgorithms,
  getMlModel,
  inspectMlTarget,
  listDatasets,
  listMlModels,
  predictWithModel,
  trainMlModel,
} from "../api.js";
import {
  destroyAllCharts,
  destroyChart,
  renderActualVsPredictedChart,
  renderFeatureImportanceChart,
  renderModelComparisonChart,
  renderResidualsChart,
} from "../charts.js";
import { escapeHtml, renderKpiCard } from "../ui.js";

const mlState = {
  loadingInit: false,
  initError: null,
  datasets: [],
  catalog: { classification: [], regression: [] },
  models: [],
  selectedDatasetId: "",
  columns: [],
  loadingColumns: false,
  selectedTarget: "",
  taskTypeOverride: "",
  inspecting: false,
  inspectError: null,
  inspection: null,
  selectedFeatures: new Set(),
  selectedAlgorithm: "",
  hyperparameters: {},
  preprocessing: {
    numeric_imputation: "median",
    categorical_imputation: "most_frequent",
    numeric_scaling: "standard",
    categorical_encoding: "onehot",
    test_size: 0.2,
    random_state: 42,
    stratify: true,
  },
  modelName: "",
  training: false,
  selectedModelId: null,
  selectedModelDetail: null,
  loadingModelDetail: false,
  confirmDeleteModelId: null,
  deletingModelId: null,
  compareSelectedIds: new Set(),
  comparing: false,
  compareError: null,
  compareResult: null,
  predicting: false,
  predictError: null,
  predictResult: null,
  predictionDraft: {},
  alert: null,
  inspectSeq: 0,
  detailSeq: 0,
};

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatMetric(value) {
  if (value === null || value === undefined) return "—";
  return typeof value === "number" ? value.toFixed(4).replace(/\.?0+$/, "") : String(value);
}

function formatDate(isoString) {
  const date = new Date(isoString);
  return Number.isNaN(date.getTime()) ? String(isoString) : date.toLocaleString();
}

function setAlert(type, message) {
  mlState.alert = message ? { type, message } : null;
}

function getAlgorithmsForTask(taskType) {
  return taskType === "regression"
    ? mlState.catalog.regression || []
    : mlState.catalog.classification || [];
}

function getActiveAlgorithmSpec() {
  if (!mlState.inspection) return null;
  const list = getAlgorithmsForTask(mlState.inspection.effective_task_type);
  return list.find((item) => item.id === mlState.selectedAlgorithm) || list[0] || null;
}

function syncAlgorithmSelection() {
  if (!mlState.inspection) {
    mlState.selectedAlgorithm = "";
    mlState.hyperparameters = {};
    return;
  }
  const available = getAlgorithmsForTask(mlState.inspection.effective_task_type);
  const existing = available.find((item) => item.id === mlState.selectedAlgorithm);
  const chosen = existing || available[0] || null;

  if (!chosen) {
    mlState.selectedAlgorithm = "";
    mlState.hyperparameters = {};
    return;
  }

  if (!existing) {
    mlState.selectedAlgorithm = chosen.id;
    mlState.hyperparameters = {};
    for (const hp of chosen.hyperparameters) {
      mlState.hyperparameters[hp.name] = hp.default;
    }
  }
}

function resetPredictionDraft(detail) {
  mlState.predictionDraft = {};
  mlState.predictResult = null;
  mlState.predictError = null;
  if (!detail?.feature_schema) return;
  for (const feat of detail.feature_schema) {
    mlState.predictionDraft[feat.name] = "";
  }
}

function renderAlertSlot(root) {
  const host = root.querySelector("#ml-alert-slot");
  if (!host) return;
  if (!mlState.alert) {
    host.innerHTML = "";
    return;
  }
  host.innerHTML = `
    <div class="di-alert di-alert-${escapeHtml(mlState.alert.type)}" role="alert">
      <span>${escapeHtml(mlState.alert.message)}</span>
      <button class="btn btn-ghost btn-sm" type="button" data-action="dismiss-alert">Dismiss</button>
    </div>
  `;
}

function renderSetupPanel(root) {
  const host = root.querySelector("#ml-setup-panel");
  if (!host) return;

  if (mlState.loadingInit) {
    host.innerHTML = `<div class="loading-state">Loading datasets and ML algorithm catalog...</div>`;
    return;
  }

  if (mlState.initError) {
    host.innerHTML = `
      <div class="empty-state">
        <p style="margin-bottom: 10px;">${escapeHtml(mlState.initError)}</p>
        <button class="btn btn-secondary btn-sm" type="button" data-action="retry-init">Retry</button>
      </div>
    `;
    return;
  }

  if (mlState.datasets.length === 0) {
    host.innerHTML = `
      <div class="section-header">
        <div>
          <h2 class="section-title">1. Dataset & Target Setup</h2>
          <p class="section-subtitle">Select a CSV dataset from Data Intelligence to begin training</p>
        </div>
      </div>
      <div class="empty-state">
        <p style="margin-bottom: 12px;">No uploaded CSV datasets are available yet.</p>
        <button class="btn btn-primary" type="button" data-action="goto-data-intelligence">
          Go to Data Intelligence to Upload CSV
        </button>
      </div>
    `;
    return;
  }

  const inspection = mlState.inspection;
  const allowRegressionOverride =
    !inspection || inspection.target_logical_type === "numeric";
  const activeAlgo = getActiveAlgorithmSpec();
  const availableAlgos = inspection
    ? getAlgorithmsForTask(inspection.effective_task_type)
    : [];

  host.innerHTML = `
    <div class="section-header">
      <div>
        <h2 class="section-title">1. Experiment Setup & Pipeline Training</h2>
        <p class="section-subtitle">Reuse an uploaded CSV without duplication, inspect target, and fit a Scikit-learn pipeline</p>
      </div>
      <button class="btn btn-secondary btn-sm" type="button" data-action="refresh-all" ${mlState.training ? "disabled" : ""}>
        Refresh Data
      </button>
    </div>

    <div class="ml-form-grid">
      <div class="ml-field">
        <label class="ml-label" for="ml-dataset-select">Dataset</label>
        <select id="ml-dataset-select" class="ml-select" ${mlState.training ? "disabled" : ""}>
          ${mlState.datasets
            .map(
              (ds) => `
              <option value="${escapeHtml(ds.dataset_id)}" ${ds.dataset_id === mlState.selectedDatasetId ? "selected" : ""}>
                ${escapeHtml(ds.original_filename)} (${escapeHtml(formatBytes(ds.size_bytes))})
              </option>
            `
            )
            .join("")}
        </select>
      </div>

      <div class="ml-field">
        <label class="ml-label" for="ml-target-select">Target Column</label>
        <select id="ml-target-select" class="ml-select" ${mlState.loadingColumns || mlState.columns.length === 0 || mlState.training ? "disabled" : ""}>
          ${
            mlState.loadingColumns
              ? `<option value="">Loading columns...</option>`
              : mlState.columns
                  .map(
                    (col) => `
                    <option value="${escapeHtml(col)}" ${col === mlState.selectedTarget ? "selected" : ""}>
                      ${escapeHtml(col)}
                    </option>
                  `
                  )
                  .join("")
          }
        </select>
      </div>

      <div class="ml-field">
        <label class="ml-label" for="ml-task-override">Task Type</label>
        <select id="ml-task-override" class="ml-select" ${mlState.training ? "disabled" : ""}>
          <option value="" ${mlState.taskTypeOverride === "" ? "selected" : ""}>Auto-detect (Suggested)</option>
          <option value="classification" ${mlState.taskTypeOverride === "classification" ? "selected" : ""}>Classification (Override)</option>
          ${
            allowRegressionOverride
              ? `<option value="regression" ${mlState.taskTypeOverride === "regression" ? "selected" : ""}>Regression (Override)</option>`
              : ""
          }
        </select>
      </div>

      <div class="ml-field" style="justify-content: flex-end;">
        <button
          class="btn btn-secondary btn-sm"
          style="height: 36px;"
          type="button"
          data-action="inspect-target"
          ${!mlState.selectedDatasetId || !mlState.selectedTarget || mlState.inspecting || mlState.training ? "disabled" : ""}
        >
          ${mlState.inspecting ? "Inspecting..." : "Inspect Target"}
        </button>
      </div>
    </div>

    ${
      mlState.inspectError
        ? `<div class="di-alert di-alert-error" style="margin-top: 14px;"><span>${escapeHtml(mlState.inspectError)}</span></div>`
        : ""
    }

    ${
      inspection
        ? `
      <div style="margin-top: 16px; display: flex; flex-direction: column; gap: 14px;">
        <div class="ml-reason-box">
          <div class="ml-pill-row" style="margin-bottom: 8px;">
            <span class="type-badge type-${inspection.effective_task_type === "classification" ? "numeric" : "categorical"}">
              Effective: ${escapeHtml(inspection.effective_task_type)}
            </span>
            <span class="nav-tag ${inspection.is_ambiguous ? "nav-tag-progress" : "nav-tag-active"}">
              ${inspection.is_ambiguous ? "Ambiguous Numeric Target" : `Suggested: ${escapeHtml(inspection.suggested_task_type)}`}
            </span>
            ${
              inspection.is_manual_override
                ? `<span class="nav-tag nav-tag-progress">Manual Override Active</span>`
                : ""
            }
            <span class="code-inline">Usable rows: ${escapeHtml(inspection.usable_rows.toLocaleString())} / ${escapeHtml(inspection.total_rows.toLocaleString())}</span>
            ${
              inspection.class_labels.length > 0
                ? `<span class="code-inline">Classes (${escapeHtml(inspection.class_labels.length)}): ${escapeHtml(inspection.class_labels.slice(0, 6).join(", "))}${inspection.class_labels.length > 6 ? "..." : ""}</span>`
                : ""
            }
          </div>
          <div>${escapeHtml(inspection.detection_reason)}</div>
        </div>

        ${
          inspection.warnings.length > 0
            ? `
          <ul class="ml-warning-list">
            ${inspection.warnings.map((w) => `<li class="ml-warning-item">${escapeHtml(w)}</li>`).join("")}
          </ul>`
            : ""
        }

        <div>
          <div class="section-header" style="margin-bottom: 8px;">
            <span class="ml-label">Feature Columns (${escapeHtml(mlState.selectedFeatures.size)} selected)</span>
            <span class="ml-help">${escapeHtml(inspection.unsupported_columns.length)} unsupported date/datetime column(s) excluded</span>
          </div>
          <div class="ml-feature-chips">
            ${inspection.features
              .map((feat) => {
                const checked = mlState.selectedFeatures.has(feat.name);
                return `
                  <label class="ml-feature-chip ${!feat.is_supported ? "is-disabled" : ""}" title="${escapeHtml(feat.warning || feat.pandas_dtype)}">
                    <span style="display: flex; align-items: center; gap: 6px; min-width: 0;">
                      <input
                        type="checkbox"
                        data-feature-toggle="${escapeHtml(feat.name)}"
                        ${checked ? "checked" : ""}
                        ${!feat.is_supported || mlState.training ? "disabled" : ""}
                      />
                      <span class="dataset-name">${escapeHtml(feat.name)}</span>
                    </span>
                    <span class="type-badge type-${escapeHtml(feat.logical_type)}">${escapeHtml(feat.logical_type)}</span>
                  </label>
                `;
              })
              .join("")}
          </div>
        </div>

        <hr style="border: none; border-top: 1px solid var(--border-subtle);" />

        <div class="ml-form-grid">
          <div class="ml-field">
            <label class="ml-label" for="ml-algorithm-select">Algorithm (${escapeHtml(inspection.effective_task_type)})</label>
            <select id="ml-algorithm-select" class="ml-select" ${mlState.training ? "disabled" : ""}>
              ${availableAlgos
                .map(
                  (algo) => `
                  <option value="${escapeHtml(algo.id)}" ${algo.id === activeAlgo?.id ? "selected" : ""}>
                    ${escapeHtml(algo.name)}
                  </option>
                `
                )
                .join("")}
            </select>
            ${activeAlgo ? `<span class="ml-help">${escapeHtml(activeAlgo.description)}</span>` : ""}
          </div>

          <div class="ml-field">
            <label class="ml-label" for="ml-model-name">Model Name (Optional)</label>
            <input
              id="ml-model-name"
              class="ml-input"
              type="text"
              maxlength="120"
              placeholder="${escapeHtml(activeAlgo ? `${activeAlgo.name} (${inspection.target_column})` : "My Model")}"
              value="${escapeHtml(mlState.modelName)}"
              ${mlState.training ? "disabled" : ""}
            />
          </div>

          <div class="ml-field">
            <label class="ml-label" for="ml-test-size">Test Split Size (0.1 – 0.5)</label>
            <input
              id="ml-test-size"
              class="ml-input"
              type="number"
              min="0.1"
              max="0.5"
              step="0.05"
              value="${escapeHtml(mlState.preprocessing.test_size)}"
              ${mlState.training ? "disabled" : ""}
            />
          </div>

          <div class="ml-field">
            <label class="ml-label" for="ml-random-state">Random State</label>
            <input
              id="ml-random-state"
              class="ml-input"
              type="number"
              min="0"
              max="99999"
              step="1"
              value="${escapeHtml(mlState.preprocessing.random_state)}"
              ${mlState.training ? "disabled" : ""}
            />
          </div>
        </div>

        <div class="ml-form-grid">
          <div class="ml-field">
            <label class="ml-label" for="ml-num-imp">Numeric Imputation</label>
            <select id="ml-num-imp" class="ml-select" ${mlState.training ? "disabled" : ""}>
              <option value="median" ${mlState.preprocessing.numeric_imputation === "median" ? "selected" : ""}>Median</option>
              <option value="mean" ${mlState.preprocessing.numeric_imputation === "mean" ? "selected" : ""}>Mean</option>
              <option value="most_frequent" ${mlState.preprocessing.numeric_imputation === "most_frequent" ? "selected" : ""}>Most Frequent</option>
            </select>
          </div>
          <div class="ml-field">
            <label class="ml-label" for="ml-num-scale">Numeric Scaling</label>
            <select id="ml-num-scale" class="ml-select" ${mlState.training ? "disabled" : ""}>
              <option value="standard" ${mlState.preprocessing.numeric_scaling === "standard" ? "selected" : ""}>StandardScaler</option>
              <option value="minmax" ${mlState.preprocessing.numeric_scaling === "minmax" ? "selected" : ""}>MinMaxScaler</option>
              <option value="none" ${mlState.preprocessing.numeric_scaling === "none" ? "selected" : ""}>None</option>
            </select>
          </div>
          <div class="ml-field">
            <label class="ml-label" for="ml-cat-imp">Categorical Imputation</label>
            <select id="ml-cat-imp" class="ml-select" ${mlState.training ? "disabled" : ""}>
              <option value="most_frequent" ${mlState.preprocessing.categorical_imputation === "most_frequent" ? "selected" : ""}>Most Frequent</option>
              <option value="constant" ${mlState.preprocessing.categorical_imputation === "constant" ? "selected" : ""}>Constant (__missing__)</option>
            </select>
          </div>
          <div class="ml-field">
            <label class="ml-label" for="ml-cat-enc">Categorical Encoding</label>
            <select id="ml-cat-enc" class="ml-select" ${mlState.training ? "disabled" : ""}>
              <option value="onehot" ${mlState.preprocessing.categorical_encoding === "onehot" ? "selected" : ""}>One-Hot (Sparse)</option>
              <option value="ordinal" ${mlState.preprocessing.categorical_encoding === "ordinal" ? "selected" : ""}>Ordinal</option>
            </select>
          </div>
        </div>

        ${
          activeAlgo && activeAlgo.hyperparameters.length > 0
            ? `
          <div>
            <div class="ml-label" style="margin-bottom: 8px;">Hyperparameters (${escapeHtml(activeAlgo.name)})</div>
            <div class="ml-form-grid">
              ${activeAlgo.hyperparameters
                .map((hp) => {
                  const val = mlState.hyperparameters[hp.name] ?? hp.default;
                  if (hp.param_type === "bool") {
                    return `
                      <div class="ml-field">
                        <label class="ml-checkbox-row" style="padding-top: 6px;">
                          <input type="checkbox" data-hp-name="${escapeHtml(hp.name)}" data-hp-type="bool" ${val ? "checked" : ""} ${mlState.training ? "disabled" : ""} />
                          <span>${escapeHtml(hp.name)}</span>
                        </label>
                        <span class="ml-help">${escapeHtml(hp.description)}</span>
                      </div>
                    `;
                  }
                  if (hp.param_type === "enum") {
                    return `
                      <div class="ml-field">
                        <label class="ml-label" for="hp-${escapeHtml(hp.name)}">${escapeHtml(hp.name)}</label>
                        <select id="hp-${escapeHtml(hp.name)}" class="ml-select" data-hp-name="${escapeHtml(hp.name)}" data-hp-type="enum" ${mlState.training ? "disabled" : ""}>
                          ${(hp.choices || [])
                            .map(
                              (choice) => `
                              <option value="${escapeHtml(choice)}" ${String(val) === choice ? "selected" : ""}>
                                ${escapeHtml(choice)}
                              </option>
                            `
                            )
                            .join("")}
                        </select>
                        <span class="ml-help">${escapeHtml(hp.description)}</span>
                      </div>
                    `;
                  }
                  const step = hp.param_type === "float" ? "any" : "1";
                  return `
                    <div class="ml-field">
                      <label class="ml-label" for="hp-${escapeHtml(hp.name)}">${escapeHtml(hp.name)} (${escapeHtml(hp.min_value)} – ${escapeHtml(hp.max_value)})</label>
                      <input
                        id="hp-${escapeHtml(hp.name)}"
                        class="ml-input"
                        type="number"
                        data-hp-name="${escapeHtml(hp.name)}"
                        data-hp-type="${escapeHtml(hp.param_type)}"
                        min="${escapeHtml(hp.min_value)}"
                        max="${escapeHtml(hp.max_value)}"
                        step="${step}"
                        value="${escapeHtml(val)}"
                        ${mlState.training ? "disabled" : ""}
                      />
                      <span class="ml-help">${escapeHtml(hp.description)}</span>
                    </div>
                  `;
                })
                .join("")}
            </div>
          </div>`
            : ""
        }

        <div class="upload-actions" style="justify-content: space-between;">
          ${
            inspection.effective_task_type === "classification"
              ? `
            <label class="ml-checkbox-row">
              <input id="ml-stratify-check" type="checkbox" ${mlState.preprocessing.stratify ? "checked" : ""} ${mlState.training ? "disabled" : ""} />
              <span>Stratified train/test split</span>
            </label>`
              : `<span></span>`
          }
          <button
            id="ml-train-btn"
            class="btn btn-primary"
            type="button"
            data-action="train-model"
            ${mlState.training || mlState.selectedFeatures.size === 0 || !activeAlgo ? "disabled" : ""}
          >
            ${mlState.training ? "Training Pipeline..." : "Train & Save Model"}
          </button>
        </div>
      </div>`
        : ""
    }
  `;
}

function renderSavedModelsPanel(root) {
  const host = root.querySelector("#ml-models-panel");
  if (!host) return;

  const compareCount = mlState.compareSelectedIds.size;

  let bodyHtml = "";
  if (mlState.models.length === 0) {
    bodyHtml = `
      <div class="empty-state">
        No trained models saved yet. Inspect a dataset target above and click <strong>Train & Save Model</strong>.
      </div>
    `;
  } else {
    bodyHtml = `
      <div class="dataset-list" style="max-height: 360px;">
        ${mlState.models
          .map((m) => {
            const isSelected = m.model_id === mlState.selectedModelId;
            const isChecked = mlState.compareSelectedIds.has(m.model_id);
            const isConfirming = mlState.confirmDeleteModelId === m.model_id;
            const isDeleting = mlState.deletingModelId === m.model_id;

            return `
              <div class="dataset-item ${isSelected ? "is-selected" : ""}">
                <label style="display: flex; align-items: center; cursor: pointer;" title="Select for comparison">
                  <input type="checkbox" data-compare-id="${escapeHtml(m.model_id)}" ${isChecked ? "checked" : ""} />
                </label>
                <div class="dataset-info" data-action="select-model" data-id="${escapeHtml(m.model_id)}" role="button" tabindex="0">
                  <div class="dataset-name">${escapeHtml(m.model_name)}</div>
                  <div class="dataset-meta">
                    <span>${escapeHtml(m.algorithm_name)}</span>
                    <span>${escapeHtml(m.task_type)}</span>
                    <span>${escapeHtml(m.primary_metric_name)}: ${escapeHtml(formatMetric(m.primary_metric_value))}</span>
                    <span>${escapeHtml(m.dataset_filename)} -> ${escapeHtml(m.target_column)}</span>
                    <span>${escapeHtml(m.training_duration_ms)} ms · ${escapeHtml(formatBytes(m.artifact_size_bytes))}</span>
                    <span>${escapeHtml(formatDate(m.created_at_utc))}</span>
                  </div>
                </div>
                <div class="dataset-actions">
                  ${
                    isConfirming
                      ? `
                        <button class="btn btn-danger btn-sm" type="button" data-action="confirm-delete-model" data-id="${escapeHtml(m.model_id)}" ${isDeleting ? "disabled" : ""}>
                          ${isDeleting ? "Deleting..." : "Confirm"}
                        </button>
                        <button class="btn btn-ghost btn-sm" type="button" data-action="cancel-delete-model" ${isDeleting ? "disabled" : ""}>
                          Cancel
                        </button>
                      `
                      : `
                        <button class="btn btn-danger-ghost btn-sm" type="button" data-action="prompt-delete-model" data-id="${escapeHtml(m.model_id)}">
                          Delete
                        </button>
                      `
                  }
                </div>
              </div>
            `;
          })
          .join("")}
      </div>
    `;
  }

  host.innerHTML = `
    <div class="section-header">
      <div>
        <h2 class="section-title">2. Saved Models (${escapeHtml(mlState.models.length)})</h2>
        <p class="section-subtitle">Click a model to inspect evaluation & run predictions, or check 2+ compatible models to compare</p>
      </div>
      <div class="ml-pill-row">
        <button
          class="btn btn-primary btn-sm"
          type="button"
          data-action="compare-models"
          ${compareCount < 2 || mlState.comparing ? "disabled" : ""}
        >
          ${mlState.comparing ? "Comparing..." : `Compare (${compareCount})`}
        </button>
        ${
          compareCount > 0
            ? `<button class="btn btn-ghost btn-sm" type="button" data-action="clear-compare">Clear</button>`
            : ""
        }
      </div>
    </div>
    ${
      mlState.compareError
        ? `<div class="di-alert di-alert-error" style="margin-bottom: 12px;"><span>${escapeHtml(mlState.compareError)}</span></div>`
        : ""
    }
    ${bodyHtml}
  `;
}

function renderComparisonPanel(root) {
  const host = root.querySelector("#ml-compare-panel");
  if (!host) return;

  const cmp = mlState.compareResult;
  if (!cmp) {
    host.innerHTML = "";
    host.hidden = true;
    return;
  }
  host.hidden = false;

  const isCls = cmp.task_type === "classification";
  host.innerHTML = `
    <section class="card">
      <div class="section-header">
        <div>
          <h2 class="section-title">Model Comparison (${escapeHtml(cmp.dataset_filename)} · ${escapeHtml(cmp.target_column)})</h2>
          <p class="section-subtitle">
            Task: ${escapeHtml(cmp.task_type)} · Split: ${escapeHtml(cmp.test_size)} (seed ${escapeHtml(cmp.random_state)}) · Ranked by ${escapeHtml(cmp.ranking_metric)}
          </p>
        </div>
        <button class="btn btn-ghost btn-sm" type="button" data-action="close-compare">Close</button>
      </div>
      <div class="ml-grid-2">
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Algorithm</th>
                ${
                  isCls
                    ? "<th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th>"
                    : "<th>R²</th><th>RMSE</th><th>MAE</th><th>MSE</th>"
                }
                <th>Duration</th>
              </tr>
            </thead>
            <tbody>
              ${cmp.models
                .map((m) => {
                  const isBest = m.model_id === cmp.best_model_id;
                  return `
                    <tr>
                      <td>
                        <strong>${escapeHtml(m.model_name)}</strong>
                        ${isBest ? `<span class="ml-best-badge">Best</span>` : ""}
                      </td>
                      <td>${escapeHtml(m.algorithm_name)}</td>
                      ${
                        isCls
                          ? `
                            <td>${escapeHtml(formatMetric(m.classification_metrics?.accuracy))}</td>
                            <td>${escapeHtml(formatMetric(m.classification_metrics?.precision_weighted))}</td>
                            <td>${escapeHtml(formatMetric(m.classification_metrics?.recall_weighted))}</td>
                            <td>${escapeHtml(formatMetric(m.classification_metrics?.f1_weighted))}</td>
                          `
                          : `
                            <td>${escapeHtml(formatMetric(m.regression_metrics?.r2))}</td>
                            <td>${escapeHtml(formatMetric(m.regression_metrics?.rmse))}</td>
                            <td>${escapeHtml(formatMetric(m.regression_metrics?.mae))}</td>
                            <td>${escapeHtml(formatMetric(m.regression_metrics?.mse))}</td>
                          `
                      }
                      <td>${escapeHtml(m.training_duration_ms)} ms</td>
                    </tr>
                  `;
                })
                .join("")}
            </tbody>
          </table>
        </div>
        <div id="ml-compare-chart-wrap" class="chart-canvas-wrap">
          <canvas id="ml-compare-chart"></canvas>
        </div>
      </div>
    </section>
  `;

  const canvas = host.querySelector("#ml-compare-chart");
  const result = renderModelComparisonChart(canvas, cmp);
  if (!result.rendered) {
    host.querySelector("#ml-compare-chart-wrap").innerHTML =
      `<div class="chart-empty">${escapeHtml(result.reason)}</div>`;
  }
}

function renderConfusionMatrixHtml(cmMetrics) {
  const labels = cmMetrics?.class_labels || [];
  const matrix = cmMetrics?.confusion_matrix || [];
  if (labels.length === 0 || matrix.length === 0) {
    return `<div class="chart-empty">No confusion matrix data available.</div>`;
  }

  return `
    <div class="table-scroll">
      <table class="cm-table" aria-label="Classification Confusion Matrix">
        <thead>
          <tr>
            <th scope="col">Actual \\ Predicted</th>
            ${labels.map((lbl) => `<th scope="col">${escapeHtml(lbl)}</th>`).join("")}
          </tr>
        </thead>
        <tbody>
          ${matrix
            .map(
              (row, rIdx) => `
              <tr>
                <th scope="row">${escapeHtml(labels[rIdx] ?? rIdx)}</th>
                ${row
                  .map(
                    (val, cIdx) => `
                    <td class="${rIdx === cIdx ? "cm-diag" : "cm-off"}">${escapeHtml(val)}</td>
                  `
                  )
                  .join("")}
              </tr>
            `
            )
            .join("")}
        </tbody>
      </table>
    </div>
  `;
}

function renderPredictionCardHtml(detail) {
  const result = mlState.predictResult;

  return `
    <section class="card" id="ml-predict-panel">
      <div class="section-header">
        <div>
          <h2 class="section-title">4. Interactive Prediction (${escapeHtml(detail.model_name)})</h2>
          <p class="section-subtitle">Submit feature values through the saved preprocessing + estimator pipeline</p>
        </div>
        <button class="btn btn-secondary btn-sm" type="button" data-action="fill-sample-predict" ${mlState.predicting ? "disabled" : ""}>
          Fill Sample Values
        </button>
      </div>

      <form id="ml-predict-form">
        <div class="ml-form-grid">
          ${detail.feature_schema
            .map((feat) => {
              const current = mlState.predictionDraft[feat.name] ?? "";
              if (feat.logical_type === "boolean") {
                return `
                  <div class="ml-field">
                    <label class="ml-label" for="pred-${escapeHtml(feat.name)}">${escapeHtml(feat.name)} (boolean)</label>
                    <select id="pred-${escapeHtml(feat.name)}" class="ml-select" data-pred-field="${escapeHtml(feat.name)}">
                      <option value="" ${current === "" ? "selected" : ""}>Missing (Impute)</option>
                      <option value="true" ${current === "true" ? "selected" : ""}>True</option>
                      <option value="false" ${current === "false" ? "selected" : ""}>False</option>
                    </select>
                  </div>
                `;
              }
              if (feat.logical_type === "numeric") {
                const hint =
                  feat.min_value !== null && feat.max_value !== null
                    ? `${feat.min_value} to ${feat.max_value}`
                    : "Leave blank to impute";
                return `
                  <div class="ml-field">
                    <label class="ml-label" for="pred-${escapeHtml(feat.name)}">${escapeHtml(feat.name)} (numeric)</label>
                    <input
                      id="pred-${escapeHtml(feat.name)}"
                      class="ml-input"
                      type="number"
                      step="any"
                      placeholder="${escapeHtml(hint)}"
                      data-pred-field="${escapeHtml(feat.name)}"
                      value="${escapeHtml(current)}"
                    />
                  </div>
                `;
              }
              const listId = `dl-${escapeHtml(feat.name)}`;
              return `
                <div class="ml-field">
                  <label class="ml-label" for="pred-${escapeHtml(feat.name)}">${escapeHtml(feat.name)} (categorical)</label>
                  <input
                    id="pred-${escapeHtml(feat.name)}"
                    class="ml-input"
                    type="text"
                    list="${listId}"
                    placeholder="Enter value or leave blank to impute"
                    data-pred-field="${escapeHtml(feat.name)}"
                    value="${escapeHtml(current)}"
                  />
                  <datalist id="${listId}">
                    ${feat.categories.map((cat) => `<option value="${escapeHtml(cat)}"></option>`).join("")}
                  </datalist>
                </div>
              `;
            })
            .join("")}
        </div>

        <div class="upload-actions">
          <button class="btn btn-primary" type="submit" ${mlState.predicting ? "disabled" : ""}>
            ${mlState.predicting ? "Predicting..." : `Predict ${escapeHtml(detail.target_column)}`}
          </button>
        </div>
      </form>

      ${
        mlState.predictError
          ? `<div class="di-alert di-alert-error" style="margin-top: 14px;"><span>${escapeHtml(mlState.predictError)}</span></div>`
          : ""
      }

      ${
        result && result.results?.[0]
          ? `
        <div class="ml-reason-box" style="margin-top: 14px;">
          <div style="font-size: 12px; color: var(--text-muted); margin-bottom: 4px;">
            Predicted ${escapeHtml(detail.target_column)}
          </div>
          <div style="font-size: 22px; font-weight: 700; color: var(--accent-cyan);">
            ${escapeHtml(result.results[0].prediction)}
          </div>
          ${
            result.results[0].probabilities
              ? `
            <div class="prob-list">
              ${Object.entries(result.results[0].probabilities)
                .sort((a, b) => b[1] - a[1])
                .map(([label, prob]) => {
                  const pct = (prob * 100).toFixed(1);
                  return `
                    <div class="prob-row">
                      <div class="prob-header">
                        <span>${escapeHtml(label)}</span>
                        <span class="telemetry-val">${escapeHtml(pct)}%</span>
                      </div>
                      <div class="prob-track">
                        <div class="prob-fill" style="width: ${escapeHtml(pct)}%;"></div>
                      </div>
                    </div>
                  `;
                })
                .join("")}
            </div>`
              : ""
          }
        </div>`
          : ""
      }
    </section>
  `;
}

function renderModelDetailPanel(root) {
  const host = root.querySelector("#ml-detail-panel");
  if (!host) return;

  // Destroy evaluation/importance canvases cleanly before replacing HTML.
  destroyChart(host.querySelector("#ml-fi-chart"));
  destroyChart(host.querySelector("#ml-avp-chart"));
  destroyChart(host.querySelector("#ml-res-chart"));

  if (!mlState.selectedModelId) {
    host.innerHTML = `
      <section class="card empty-state">
        Select a saved model above (or train a new one) to inspect metrics, evaluation charts, feature importance, and live predictions.
      </section>
    `;
    return;
  }

  if (mlState.loadingModelDetail) {
    host.innerHTML = `<section class="card loading-state">Loading saved model evaluation...</section>`;
    return;
  }

  const detail = mlState.selectedModelDetail;
  if (!detail) {
    host.innerHTML = "";
    return;
  }

  const isCls = detail.task_type === "classification";
  const kpis = [
    {
      label: `Primary Metric (${detail.primary_metric_name})`,
      value: formatMetric(detail.primary_metric_value),
      meta: `${detail.algorithm_name}`,
    },
    {
      label: "Task & Target",
      value: detail.task_type,
      meta: `${detail.dataset_filename} -> ${detail.target_column}`,
    },
    {
      label: "Train / Test Split",
      value: `${detail.train_rows} / ${detail.test_rows}`,
      meta: `${detail.feature_count} feature(s) · seed ${detail.preprocessing.random_state}`,
    },
    {
      label: "Training & Artifact",
      value: `${detail.training_duration_ms} ms`,
      meta: formatBytes(detail.artifact_size_bytes),
    },
  ];

  const metricCards = isCls
    ? [
        ["Accuracy", formatMetric(detail.classification_metrics?.accuracy)],
        ["Weighted Precision", formatMetric(detail.classification_metrics?.precision_weighted)],
        ["Weighted Recall", formatMetric(detail.classification_metrics?.recall_weighted)],
        ["Weighted F1", formatMetric(detail.classification_metrics?.f1_weighted)],
      ]
    : [
        ["R² Score", formatMetric(detail.regression_metrics?.r2)],
        ["RMSE", formatMetric(detail.regression_metrics?.rmse)],
        ["MAE", formatMetric(detail.regression_metrics?.mae)],
        ["MSE", formatMetric(detail.regression_metrics?.mse)],
      ];

  host.innerHTML = `
    <section class="kpi-grid" aria-label="Model Summary Metrics">
      ${kpis.map(renderKpiCard).join("")}
    </section>

    <section class="card">
      <div class="section-header">
        <div>
          <h2 class="section-title">3. Evaluation Metrics (${escapeHtml(detail.model_name)})</h2>
          <p class="section-subtitle">
            Preprocessing: ${escapeHtml(detail.preprocessing.numeric_imputation)} / ${escapeHtml(detail.preprocessing.numeric_scaling)} scaling / ${escapeHtml(detail.preprocessing.categorical_encoding)} encoding
          </p>
        </div>
        <span class="nav-tag nav-tag-active">${escapeHtml(detail.algorithm_name)}</span>
      </div>

      ${
        detail.warnings.length > 0
          ? `<ul class="ml-warning-list" style="margin-bottom: 14px;">${detail.warnings.map((w) => `<li class="ml-warning-item">${escapeHtml(w)}</li>`).join("")}</ul>`
          : ""
      }

      <div class="stats-kv-grid" style="grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); margin-bottom: 16px;">
        ${metricCards
          .map(
            ([lbl, val]) => `
            <div class="stats-kv-item">
              <div class="stats-kv-label">${escapeHtml(lbl)}</div>
              <div class="stats-kv-val">${escapeHtml(val)}</div>
            </div>
          `
          )
          .join("")}
      </div>

      <div class="ml-grid-2">
        <div>
          <h3 class="section-title" style="margin-bottom: 10px;">
            ${isCls ? "Confusion Matrix" : "Actual vs. Predicted"}
          </h3>
          ${
            isCls
              ? renderConfusionMatrixHtml(detail.classification_metrics)
              : `<div id="ml-avp-chart-wrap" class="chart-canvas-wrap"><canvas id="ml-avp-chart"></canvas></div>`
          }
        </div>

        <div>
          <h3 class="section-title" style="margin-bottom: 10px;">Feature Importance</h3>
          <div id="ml-fi-chart-wrap" class="chart-canvas-wrap">
            <canvas id="ml-fi-chart"></canvas>
          </div>
        </div>
      </div>

      ${
        !isCls
          ? `
        <div style="margin-top: 18px;">
          <h3 class="section-title" style="margin-bottom: 10px;">Residual Plot (Actual - Predicted)</h3>
          <div id="ml-res-chart-wrap" class="chart-canvas-wrap">
            <canvas id="ml-res-chart"></canvas>
          </div>
        </div>`
          : ""
      }
    </section>

    ${renderPredictionCardHtml(detail)}
  `;

  const fiCanvas = host.querySelector("#ml-fi-chart");
  const fiResult = renderFeatureImportanceChart(fiCanvas, detail.feature_importance);
  if (!fiResult.rendered) {
    host.querySelector("#ml-fi-chart-wrap").innerHTML =
      `<div class="chart-empty">${escapeHtml(fiResult.reason)}</div>`;
  }

  if (!isCls) {
    const avpCanvas = host.querySelector("#ml-avp-chart");
    const avpRes = renderActualVsPredictedChart(avpCanvas, detail.regression_metrics);
    if (!avpRes.rendered) {
      host.querySelector("#ml-avp-chart-wrap").innerHTML =
        `<div class="chart-empty">${escapeHtml(avpRes.reason)}</div>`;
    }

    const resCanvas = host.querySelector("#ml-res-chart");
    const resChart = renderResidualsChart(resCanvas, detail.regression_metrics);
    if (!resChart.rendered) {
      host.querySelector("#ml-res-chart-wrap").innerHTML =
        `<div class="chart-empty">${escapeHtml(resChart.reason)}</div>`;
    }
  }
}

async function runTargetInspection(root) {
  if (!mlState.selectedDatasetId || !mlState.selectedTarget) return;
  const seq = ++mlState.inspectSeq;
  mlState.inspecting = true;
  mlState.inspectError = null;
  renderSetupPanel(root);

  const payload = {
    dataset_id: mlState.selectedDatasetId,
    target_column: mlState.selectedTarget,
    task_type_override: mlState.taskTypeOverride || null,
  };
  const res = await inspectMlTarget(payload);
  if (seq !== mlState.inspectSeq || !root.isConnected) return;

  mlState.inspecting = false;
  if (!res.ok) {
    mlState.inspectError = res.error || "Target inspection failed.";
    mlState.inspection = null;
    mlState.selectedFeatures = new Set();
    syncAlgorithmSelection();
    renderSetupPanel(root);
    return;
  }

  mlState.inspection = res.data;
  mlState.selectedFeatures = new Set(
    res.data.features.filter((f) => f.is_supported).map((f) => f.name)
  );
  syncAlgorithmSelection();
  renderSetupPanel(root);
}

async function loadDatasetColumns(root, datasetId) {
  mlState.selectedDatasetId = datasetId;
  mlState.columns = [];
  mlState.selectedTarget = "";
  mlState.taskTypeOverride = "";
  mlState.inspection = null;
  mlState.inspectError = null;
  mlState.loadingColumns = true;
  renderSetupPanel(root);

  const res = await fetchDatasetPreview(datasetId);
  if (!root.isConnected || mlState.selectedDatasetId !== datasetId) return;

  mlState.loadingColumns = false;
  if (!res.ok) {
    mlState.inspectError = res.error || "Unable to load dataset columns.";
    renderSetupPanel(root);
    return;
  }

  mlState.columns = res.data.columns || [];
  mlState.selectedTarget = mlState.columns[mlState.columns.length - 1] || "";
  renderSetupPanel(root);
  if (mlState.selectedTarget) {
    await runTargetInspection(root);
  }
}

async function loadModelDetail(root, modelId) {
  const seq = ++mlState.detailSeq;
  mlState.selectedModelId = modelId;
  mlState.loadingModelDetail = true;
  mlState.selectedModelDetail = null;
  renderSavedModelsPanel(root);
  renderModelDetailPanel(root);

  const res = await getMlModel(modelId);
  if (seq !== mlState.detailSeq || !root.isConnected) return;

  mlState.loadingModelDetail = false;
  if (!res.ok) {
    setAlert("error", res.error || "Unable to load saved model details.");
    mlState.selectedModelId = null;
    renderAlertSlot(root);
    renderSavedModelsPanel(root);
    renderModelDetailPanel(root);
    return;
  }

  mlState.selectedModelDetail = res.data;
  resetPredictionDraft(res.data);
  renderModelDetailPanel(root);
}

async function bootstrapWorkspace(root) {
  if (mlState.loadingInit) return;
  mlState.loadingInit = true;
  mlState.initError = null;
  renderSetupPanel(root);

  const [dsRes, algoRes, modelsRes] = await Promise.all([
    listDatasets(),
    fetchMlAlgorithms(),
    listMlModels(),
  ]);
  if (!root.isConnected) {
    mlState.loadingInit = false;
    return;
  }

  mlState.loadingInit = false;
  if (!dsRes.ok || !algoRes.ok || !modelsRes.ok) {
    mlState.initError =
      dsRes.error || algoRes.error || modelsRes.error || "Unable to connect to ML API.";
    renderSetupPanel(root);
    return;
  }

  mlState.datasets = dsRes.data.datasets || [];
  mlState.catalog = algoRes.data || { classification: [], regression: [] };
  mlState.models = modelsRes.data.models || [];

  // Keep compare selection valid across refreshes.
  const validIds = new Set(mlState.models.map((m) => m.model_id));
  mlState.compareSelectedIds = new Set(
    [...mlState.compareSelectedIds].filter((id) => validIds.has(id))
  );

  renderSavedModelsPanel(root);

  if (mlState.datasets.length > 0) {
    const keepDs = mlState.datasets.some((d) => d.dataset_id === mlState.selectedDatasetId);
    const nextDsId = keepDs ? mlState.selectedDatasetId : mlState.datasets[0].dataset_id;
    await loadDatasetColumns(root, nextDsId);
  } else {
    renderSetupPanel(root);
  }

  if (mlState.models.length > 0) {
    const keepModel = mlState.models.some((m) => m.model_id === mlState.selectedModelId);
    const nextModelId = keepModel ? mlState.selectedModelId : mlState.models[0].model_id;
    await loadModelDetail(root, nextModelId);
  } else {
    mlState.selectedModelId = null;
    mlState.selectedModelDetail = null;
    renderModelDetailPanel(root);
  }
}

async function handleTrainModel(root) {
  if (mlState.training || !mlState.inspection) return;
  const activeAlgo = getActiveAlgorithmSpec();
  if (!activeAlgo || mlState.selectedFeatures.size === 0) return;

  mlState.training = true;
  setAlert(null, "");
  renderAlertSlot(root);
  renderSetupPanel(root);

  const payload = {
    dataset_id: mlState.selectedDatasetId,
    target_column: mlState.selectedTarget,
    feature_columns: [...mlState.selectedFeatures],
    task_type_override: mlState.taskTypeOverride || null,
    algorithm: activeAlgo.id,
    hyperparameters: { ...mlState.hyperparameters },
    preprocessing: { ...mlState.preprocessing },
    model_name: mlState.modelName.trim() || null,
  };

  const res = await trainMlModel(payload);
  if (!root.isConnected) {
    mlState.training = false;
    return;
  }

  mlState.training = false;
  if (!res.ok) {
    setAlert("error", res.error || "Model training failed.");
    renderAlertSlot(root);
    renderSetupPanel(root);
    return;
  }

  const trained = res.data;
  setAlert(
    "success",
    `Trained & saved "${trained.model_name}" (${trained.primary_metric_name}: ${formatMetric(trained.primary_metric_value)}).`
  );
  mlState.modelName = "";
  mlState.selectedModelId = trained.model_id;
  mlState.selectedModelDetail = trained;
  resetPredictionDraft(trained);

  const listRes = await listMlModels();
  if (listRes.ok) {
    mlState.models = listRes.data.models || [];
  }

  renderAlertSlot(root);
  renderSetupPanel(root);
  renderSavedModelsPanel(root);
  renderModelDetailPanel(root);
}

async function handleCompareModels(root) {
  const ids = [...mlState.compareSelectedIds];
  if (ids.length < 2 || mlState.comparing) return;

  mlState.comparing = true;
  mlState.compareError = null;
  renderSavedModelsPanel(root);

  const res = await compareMlModels({ model_ids: ids });
  if (!root.isConnected) {
    mlState.comparing = false;
    return;
  }

  mlState.comparing = false;
  if (!res.ok) {
    mlState.compareError = res.error || "Models could not be compared.";
    mlState.compareResult = null;
  } else {
    mlState.compareResult = res.data;
  }

  renderSavedModelsPanel(root);
  renderComparisonPanel(root);
}

async function handleDeleteModel(root, modelId) {
  if (mlState.deletingModelId) return;
  mlState.deletingModelId = modelId;
  renderSavedModelsPanel(root);

  const res = await deleteMlModel(modelId);
  if (!root.isConnected) {
    mlState.deletingModelId = null;
    return;
  }

  mlState.deletingModelId = null;
  mlState.confirmDeleteModelId = null;

  if (!res.ok) {
    setAlert("error", res.error || "Failed to delete model.");
    renderAlertSlot(root);
    renderSavedModelsPanel(root);
    return;
  }

  mlState.compareSelectedIds.delete(modelId);
  if (mlState.compareResult?.models.some((m) => m.model_id === modelId)) {
    mlState.compareResult = null;
    destroyChart(root.querySelector("#ml-compare-chart"));
    renderComparisonPanel(root);
  }

  const listRes = await listMlModels();
  mlState.models = listRes.ok ? listRes.data.models || [] : [];

  if (mlState.selectedModelId === modelId) {
    mlState.selectedModelId = mlState.models[0]?.model_id || null;
    if (mlState.selectedModelId) {
      await loadModelDetail(root, mlState.selectedModelId);
    } else {
      mlState.selectedModelDetail = null;
      renderModelDetailPanel(root);
    }
  }

  setAlert("success", "Saved model deleted.");
  renderAlertSlot(root);
  renderSavedModelsPanel(root);
}

async function handlePredictSubmit(root) {
  const detail = mlState.selectedModelDetail;
  if (!detail || mlState.predicting) return;

  const record = {};
  for (const feat of detail.feature_schema) {
    const raw = mlState.predictionDraft[feat.name];
    if (raw === "" || raw === undefined || raw === null) {
      record[feat.name] = null;
    } else if (feat.logical_type === "numeric") {
      const parsed = Number(raw);
      if (!Number.isFinite(parsed)) {
        mlState.predictError = `Feature "${feat.name}" must be a finite number.`;
        renderModelDetailPanel(root);
        return;
      }
      record[feat.name] = parsed;
    } else if (feat.logical_type === "boolean") {
      record[feat.name] = raw === "true";
    } else {
      record[feat.name] = String(raw);
    }
  }

  mlState.predicting = true;
  mlState.predictError = null;
  renderModelDetailPanel(root);

  const res = await predictWithModel(detail.model_id, { records: [record] });
  if (!root.isConnected) {
    mlState.predicting = false;
    return;
  }

  mlState.predicting = false;
  if (!res.ok) {
    mlState.predictError = res.error || "Prediction request failed.";
    mlState.predictResult = null;
  } else {
    mlState.predictResult = res.data;
  }
  renderModelDetailPanel(root);
}

function bindMlEvents(root, navigateTo) {
  root.addEventListener("click", (event) => {
    const actionEl = event.target.closest("[data-action]");
    if (!actionEl) return;
    const action = actionEl.dataset.action;
    const id = actionEl.dataset.id;

    if (action === "dismiss-alert") {
      setAlert(null, "");
      renderAlertSlot(root);
    } else if (action === "goto-data-intelligence") {
      navigateTo("data-intelligence");
    } else if (action === "retry-init" || action === "refresh-all") {
      bootstrapWorkspace(root);
    } else if (action === "inspect-target") {
      runTargetInspection(root);
    } else if (action === "train-model") {
      handleTrainModel(root);
    } else if (action === "select-model" && id) {
      if (id !== mlState.selectedModelId) {
        mlState.confirmDeleteModelId = null;
        loadModelDetail(root, id);
      }
    } else if (action === "prompt-delete-model" && id) {
      mlState.confirmDeleteModelId = id;
      renderSavedModelsPanel(root);
    } else if (action === "cancel-delete-model") {
      mlState.confirmDeleteModelId = null;
      renderSavedModelsPanel(root);
    } else if (action === "confirm-delete-model" && id) {
      handleDeleteModel(root, id);
    } else if (action === "compare-models") {
      handleCompareModels(root);
    } else if (action === "clear-compare") {
      mlState.compareSelectedIds.clear();
      mlState.compareError = null;
      mlState.compareResult = null;
      renderSavedModelsPanel(root);
      renderComparisonPanel(root);
    } else if (action === "close-compare") {
      mlState.compareResult = null;
      renderComparisonPanel(root);
    } else if (action === "fill-sample-predict" && mlState.selectedModelDetail) {
      for (const feat of mlState.selectedModelDetail.feature_schema) {
        const sample = feat.sample_values?.[0];
        if (sample !== undefined && sample !== null) {
          mlState.predictionDraft[feat.name] =
            feat.logical_type === "boolean" ? String(sample).toLowerCase() : String(sample);
        }
      }
      mlState.predictError = null;
      renderModelDetailPanel(root);
    }
  });

  root.addEventListener("change", (event) => {
    const target = event.target;

    if (target.id === "ml-dataset-select") {
      loadDatasetColumns(root, target.value);
    } else if (target.id === "ml-target-select") {
      mlState.selectedTarget = target.value;
      mlState.taskTypeOverride = "";
      runTargetInspection(root);
    } else if (target.id === "ml-task-override") {
      mlState.taskTypeOverride = target.value;
      runTargetInspection(root);
    } else if (target.dataset.featureToggle) {
      const col = target.dataset.featureToggle;
      if (target.checked) mlState.selectedFeatures.add(col);
      else mlState.selectedFeatures.delete(col);
      renderSetupPanel(root);
    } else if (target.id === "ml-algorithm-select") {
      mlState.selectedAlgorithm = target.value;
      mlState.hyperparameters = {};
      const spec = getActiveAlgorithmSpec();
      if (spec) {
        for (const hp of spec.hyperparameters) {
          mlState.hyperparameters[hp.name] = hp.default;
        }
      }
      renderSetupPanel(root);
    } else if (target.id === "ml-num-imp") {
      mlState.preprocessing.numeric_imputation = target.value;
    } else if (target.id === "ml-num-scale") {
      mlState.preprocessing.numeric_scaling = target.value;
    } else if (target.id === "ml-cat-imp") {
      mlState.preprocessing.categorical_imputation = target.value;
    } else if (target.id === "ml-cat-enc") {
      mlState.preprocessing.categorical_encoding = target.value;
    } else if (target.id === "ml-stratify-check") {
      mlState.preprocessing.stratify = target.checked;
    } else if (target.id === "ml-test-size") {
      const val = Number(target.value);
      if (Number.isFinite(val)) mlState.preprocessing.test_size = val;
    } else if (target.id === "ml-random-state") {
      const val = Number.parseInt(target.value, 10);
      if (Number.isFinite(val)) mlState.preprocessing.random_state = val;
    } else if (target.dataset.hpName) {
      const name = target.dataset.hpName;
      const type = target.dataset.hpType;
      if (type === "bool") {
        mlState.hyperparameters[name] = target.checked;
      } else if (type === "int") {
        const parsed = Number.parseInt(target.value, 10);
        if (Number.isFinite(parsed)) mlState.hyperparameters[name] = parsed;
      } else if (type === "float") {
        const parsed = Number(target.value);
        if (Number.isFinite(parsed)) mlState.hyperparameters[name] = parsed;
      } else {
        mlState.hyperparameters[name] = target.value;
      }
    } else if (target.dataset.compareId) {
      const id = target.dataset.compareId;
      if (target.checked) mlState.compareSelectedIds.add(id);
      else mlState.compareSelectedIds.delete(id);
      renderSavedModelsPanel(root);
    }
  });

  root.addEventListener("input", (event) => {
    const target = event.target;
    if (target.id === "ml-model-name") {
      mlState.modelName = target.value;
    } else if (target.dataset.predField) {
      mlState.predictionDraft[target.dataset.predField] = target.value;
    }
  });

  root.addEventListener("submit", (event) => {
    if (event.target.id === "ml-predict-form") {
      event.preventDefault();
      handlePredictSubmit(root);
    }
  });

  root.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    if (event.target.dataset?.action === "select-model") {
      event.preventDefault();
      const id = event.target.dataset.id;
      if (id && id !== mlState.selectedModelId) {
        loadModelDetail(root, id);
      }
    }
  });
}

export function renderMlEngine(container, state, navigateTo) {
  const existingRoot = container.querySelector("#ml-workspace-root");
  if (existingRoot) {
    // Preserve form inputs, selection, and active charts across periodic health refreshes.
    const offlineNotice = existingRoot.querySelector("#ml-offline-notice");
    if (offlineNotice) {
      offlineNotice.hidden = state.connectionState !== "offline";
    }
    return;
  }

  destroyAllCharts();
  container.innerHTML = `
    <div id="ml-workspace-root" class="ml-root">
      <div id="ml-offline-notice" class="di-alert di-alert-warning" ${state.connectionState === "offline" ? "" : "hidden"}>
        <span>Backend API is currently offline. Start Uvicorn on port 8000 to inspect datasets, train models, or predict.</span>
      </div>
      <div id="ml-alert-slot"></div>
      <section id="ml-setup-panel" class="card"></section>
      <section id="ml-models-panel" class="card"></section>
      <div id="ml-compare-panel" hidden></div>
      <div id="ml-detail-panel" class="ml-root"></div>
    </div>
  `;

  const root = container.querySelector("#ml-workspace-root");
  bindMlEvents(root, navigateTo);
  renderAlertSlot(root);
  renderSetupPanel(root);
  renderSavedModelsPanel(root);
  renderComparisonPanel(root);
  renderModelDetailPanel(root);
  bootstrapWorkspace(root);
}

