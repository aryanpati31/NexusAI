/**
 * Data Intelligence Workspace (Milestone 1.2):
 * CSV upload, dataset management, 10-row preview, statistical profiling, and Chart.js visuals.
 */

import {
  deleteDataset,
  fetchDatasetPreview,
  fetchDatasetProfile,
  listDatasets,
  uploadDataset,
} from "../api.js";
import {
  destroyAllCharts,
  destroyChart,
  renderColumnDistributionChart,
  renderMissingValuesChart,
  renderTypeBreakdownChart,
} from "../charts.js";
import { CONFIG } from "../config.js";
import { escapeHtml, renderKpiCard } from "../ui.js";

const diState = {
  pendingFile: null,
  uploading: false,
  loadingList: false,
  loadingDetail: false,
  datasets: [],
  listError: null,
  detailError: null,
  selectedId: null,
  confirmDeleteId: null,
  deletingId: null,
  preview: null,
  profile: null,
  selectedColumn: null,
  alert: null,
  detailRequestSeq: 0,
};

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatNumber(value) {
  if (value === null || value === undefined) return "—";
  if (typeof value === "number") {
    return Number.isInteger(value) ? value.toLocaleString() : value.toFixed(4).replace(/\.?0+$/, "");
  }
  return String(value);
}

function formatDate(isoString) {
  const date = new Date(isoString);
  return Number.isNaN(date.getTime()) ? String(isoString) : date.toLocaleString();
}

function validateFileClientSide(file) {
  if (!file) {
    return "Please choose a CSV file first.";
  }
  if (!file.name.toLowerCase().endsWith(".csv")) {
    return `Unsupported file "${file.name}". Only .csv files are allowed.`;
  }
  if (file.size === 0) {
    return `File "${file.name}" is empty (0 bytes).`;
  }
  const maxMb = CONFIG.MAX_UPLOAD_SIZE_MB || 25;
  if (file.size > maxMb * 1024 * 1024) {
    return `File "${file.name}" (${formatBytes(file.size)}) exceeds the ${maxMb} MB upload limit.`;
  }
  return null;
}

function setAlert(type, message) {
  diState.alert = message ? { type, message } : null;
}

function renderAlertBanner(root) {
  const host = root.querySelector("#di-alert-slot");
  if (!host) return;
  if (!diState.alert) {
    host.innerHTML = "";
    return;
  }
  host.innerHTML = `
    <div class="di-alert di-alert-${escapeHtml(diState.alert.type)}" role="alert">
      <span>${escapeHtml(diState.alert.message)}</span>
      <button class="btn btn-ghost btn-sm" type="button" data-action="dismiss-alert">Dismiss</button>
    </div>
  `;
}

function renderUploadPanel(root) {
  const host = root.querySelector("#di-upload-panel");
  if (!host) return;

  const file = diState.pendingFile;
  const maxMb = CONFIG.MAX_UPLOAD_SIZE_MB || 25;

  host.innerHTML = `
    <div class="section-header">
      <div>
        <h2 class="section-title">Upload CSV Dataset</h2>
        <p class="section-subtitle">Max ${escapeHtml(maxMb)} MB · CSV format only</p>
      </div>
    </div>
    <div id="di-dropzone" class="upload-dropzone" tabindex="0" role="button" aria-label="Select or drop a CSV file">
      <div class="upload-title">Drop a CSV file here or click to browse</div>
      <div class="upload-hint">Validated safely on upload and stored locally for profiling</div>
      <input id="di-file-input" type="file" accept=".csv,text/csv" hidden />
    </div>
    ${
      file
        ? `
      <div class="upload-selected">
        <span class="dataset-name">${escapeHtml(file.name)}</span>
        <span class="telemetry-val">${escapeHtml(formatBytes(file.size))}</span>
      </div>`
        : ""
    }
    <div class="upload-actions">
      <button
        id="di-upload-btn"
        class="btn btn-primary"
        type="button"
        data-action="upload-file"
        ${!file || diState.uploading ? "disabled" : ""}
      >
        ${diState.uploading ? "Uploading & Validating..." : "Upload Dataset"}
      </button>
      ${
        file && !diState.uploading
          ? `<button class="btn btn-ghost btn-sm" type="button" data-action="clear-file">Clear</button>`
          : ""
      }
    </div>
  `;
}

function renderDatasetListPanel(root) {
  const host = root.querySelector("#di-list-panel");
  if (!host) return;

  let bodyHtml = "";
  if (diState.loadingList) {
    bodyHtml = `<div class="loading-state">Loading uploaded datasets...</div>`;
  } else if (diState.listError) {
    bodyHtml = `
      <div class="empty-state">
        <p style="margin-bottom: 10px;">${escapeHtml(diState.listError)}</p>
        <button class="btn btn-secondary btn-sm" type="button" data-action="retry-list">Retry</button>
      </div>
    `;
  } else if (diState.datasets.length === 0) {
    bodyHtml = `
      <div class="empty-state">
        No datasets uploaded yet. Upload a CSV file on the left to inspect its preview, schema, and charts.
      </div>
    `;
  } else {
    bodyHtml = `
      <div class="dataset-list">
        ${diState.datasets
          .map((ds) => {
            const isSelected = ds.dataset_id === diState.selectedId;
            const isConfirming = ds.dataset_id === diState.confirmDeleteId;
            const isDeleting = ds.dataset_id === diState.deletingId;
            const shortId = `${ds.dataset_id.slice(0, 8)}...`;

            return `
              <div class="dataset-item ${isSelected ? "is-selected" : ""}">
                <div class="dataset-info" data-action="select-dataset" data-id="${escapeHtml(ds.dataset_id)}" role="button" tabindex="0">
                  <div class="dataset-name" title="${escapeHtml(ds.original_filename)}">${escapeHtml(ds.original_filename)}</div>
                  <div class="dataset-meta">
                    <span>${escapeHtml(formatBytes(ds.size_bytes))}</span>
                    <span>${escapeHtml(formatDate(ds.created_at_utc))}</span>
                    <span title="${escapeHtml(ds.dataset_id)}">ID: ${escapeHtml(shortId)}</span>
                  </div>
                </div>
                <div class="dataset-actions">
                  ${
                    isConfirming
                      ? `
                        <button class="btn btn-danger btn-sm" type="button" data-action="confirm-delete" data-id="${escapeHtml(ds.dataset_id)}" ${isDeleting ? "disabled" : ""}>
                          ${isDeleting ? "Deleting..." : "Confirm"}
                        </button>
                        <button class="btn btn-ghost btn-sm" type="button" data-action="cancel-delete" ${isDeleting ? "disabled" : ""}>
                          Cancel
                        </button>
                      `
                      : `
                        <button class="btn btn-danger-ghost btn-sm" type="button" data-action="prompt-delete" data-id="${escapeHtml(ds.dataset_id)}">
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
        <h2 class="section-title">Uploaded Datasets (${escapeHtml(diState.datasets.length)})</h2>
        <p class="section-subtitle">Select a dataset to view its 10-row preview and profiling report</p>
      </div>
      <button class="btn btn-secondary btn-sm" type="button" data-action="retry-list" ${diState.loadingList ? "disabled" : ""}>
        Refresh
      </button>
    </div>
    ${bodyHtml}
  `;
}

function renderColumnStatsHtml(col) {
  if (!col) {
    return `<div class="empty-state">Select a column to inspect detailed statistics.</div>`;
  }

  if (col.logical_type === "numeric" && col.numeric_stats) {
    const s = col.numeric_stats;
    const items = [
      ["Mean", formatNumber(s.mean)],
      ["Median", formatNumber(s.median)],
      ["Std Dev", formatNumber(s.std)],
      ["Min", formatNumber(s.min)],
      ["25th Pct (Q25)", formatNumber(s.q25)],
      ["75th Pct (Q75)", formatNumber(s.q75)],
      ["Max", formatNumber(s.max)],
      ["Missing", `${col.missing_count} (${col.missing_percentage}%)`],
    ];
    return `
      <div class="stats-kv-grid">
        ${items
          .map(
            ([label, val]) => `
            <div class="stats-kv-item">
              <div class="stats-kv-label">${escapeHtml(label)}</div>
              <div class="stats-kv-val">${escapeHtml(val)}</div>
            </div>
          `
          )
          .join("")}
      </div>
    `;
  }

  if (!col.top_values || col.top_values.length === 0) {
    return `<div class="empty-state">No non-null values found in this column.</div>`;
  }

  return `
    <div class="table-scroll">
      <table class="data-table">
        <thead>
          <tr>
            <th>Top Value</th>
            <th>Count</th>
            <th>Share</th>
          </tr>
        </thead>
        <tbody>
          ${col.top_values
            .map(
              (entry) => `
              <tr>
                <td title="${escapeHtml(entry.value)}">${escapeHtml(entry.value)}</td>
                <td>${escapeHtml(entry.count.toLocaleString())}</td>
                <td>${escapeHtml(entry.percentage)}%</td>
              </tr>
            `
            )
            .join("")}
        </tbody>
      </table>
    </div>
  `;
}

function renderDatasetDetailsPanel(root) {
  const host = root.querySelector("#di-detail-panel");
  if (!host) return;

  destroyAllCharts();

  if (!diState.selectedId) {
    host.innerHTML = `
      <section class="card empty-state">
        Select an uploaded CSV dataset above to view its preview table, missing-value analysis, and interactive Chart.js profiling.
      </section>
    `;
    return;
  }

  if (diState.loadingDetail) {
    host.innerHTML = `
      <section class="card loading-state">
        Running Data Intelligence preview and statistical profiling...
      </section>
    `;
    return;
  }

  if (diState.detailError) {
    host.innerHTML = `
      <section class="card empty-state">
        <p style="margin-bottom: 12px;">${escapeHtml(diState.detailError)}</p>
        <button class="btn btn-secondary btn-sm" type="button" data-action="retry-detail">Retry Profiling</button>
      </section>
    `;
    return;
  }

  const profile = diState.profile;
  const preview = diState.preview;
  if (!profile || !preview) {
    host.innerHTML = "";
    return;
  }

  const activeCol =
    profile.columns.find((c) => c.name === diState.selectedColumn) || profile.columns[0] || null;
  if (activeCol) {
    diState.selectedColumn = activeCol.name;
  }

  const kpis = [
    {
      label: "Total Rows",
      value: profile.row_count.toLocaleString(),
      meta: `Previewing ${preview.returned_rows} of ${preview.total_rows.toLocaleString()}`,
    },
    {
      label: "Total Columns",
      value: profile.column_count.toLocaleString(),
      meta: `${profile.missing_overview.overall_missing_percentage}% overall missing cells`,
    },
    {
      label: "Duplicate Rows",
      value: profile.duplicate_row_count.toLocaleString(),
      meta: `${profile.missing_overview.total_missing_cells.toLocaleString()} missing cells`,
    },
    {
      label: "Memory Usage",
      value: formatBytes(profile.memory_usage_bytes),
      meta: profile.original_filename,
    },
  ];

  const previewRowsHtml =
    preview.rows.length === 0
      ? `<tr><td colspan="${Math.max(1, preview.columns.length)}">Dataset contains headers only (0 rows).</td></tr>`
      : preview.rows
          .map(
            (row) => `
            <tr>
              ${preview.columns
                .map((colName) => {
                  const cell = row[colName];
                  if (cell === null || cell === undefined) {
                    return `<td><span class="null-pill">null</span></td>`;
                  }
                  const text = String(cell);
                  return `<td title="${escapeHtml(text)}">${escapeHtml(text)}</td>`;
                })
                .join("")}
            </tr>
          `
          )
          .join("");

  host.innerHTML = `
    <section class="kpi-grid" aria-label="Dataset Metrics">
      ${kpis.map(renderKpiCard).join("")}
    </section>

    <section class="di-charts-grid">
      <div class="card">
        <div class="section-header">
          <div>
            <h2 class="section-title">Missing-Value Analysis</h2>
            <p class="section-subtitle">Percentage of missing values per column</p>
          </div>
          <span class="nav-tag ${profile.missing_overview.total_missing_cells === 0 ? "nav-tag-active" : "nav-tag-progress"}">
            ${escapeHtml(profile.missing_overview.overall_missing_percentage)}% missing
          </span>
        </div>
        <div id="di-missing-chart-wrap" class="chart-canvas-wrap">
          <canvas id="di-missing-chart"></canvas>
        </div>
      </div>

      <div class="card">
        <div class="section-header">
          <div>
            <h2 class="section-title">Logical Data Types</h2>
            <p class="section-subtitle">Detected column type distribution</p>
          </div>
        </div>
        <div id="di-types-chart-wrap" class="chart-canvas-wrap">
          <canvas id="di-types-chart"></canvas>
        </div>
      </div>
    </section>

    <section class="card">
      <div class="section-header">
        <div>
          <h2 class="section-title">Column Distribution & Statistics</h2>
          <p class="section-subtitle">Inspect histograms for numeric columns or top frequencies for categoricals</p>
        </div>
        ${
          profile.columns.length > 0
            ? `
          <select id="di-column-select" class="di-select" aria-label="Select column to inspect">
            ${profile.columns
              .map(
                (col) => `
                <option value="${escapeHtml(col.name)}" ${col.name === activeCol?.name ? "selected" : ""}>
                  ${escapeHtml(col.name)} (${escapeHtml(col.logical_type)})
                </option>
              `
              )
              .join("")}
          </select>`
            : ""
        }
      </div>
      <div class="di-explorer-grid">
        <div id="di-dist-chart-wrap" class="chart-canvas-wrap">
          <canvas id="di-dist-chart"></canvas>
        </div>
        <div id="di-col-stats-host">
          ${renderColumnStatsHtml(activeCol)}
        </div>
      </div>
    </section>

    <section class="card">
      <div class="section-header">
        <div>
          <h2 class="section-title">Dataset Preview (First ${escapeHtml(preview.returned_rows)} Rows)</h2>
          <p class="section-subtitle">Showing ${escapeHtml(preview.columns.length)} columns · horizontally scrollable for wide CSVs</p>
        </div>
      </div>
      <div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              ${preview.columns.map((col) => `<th title="${escapeHtml(col)}">${escapeHtml(col)}</th>`).join("")}
            </tr>
          </thead>
          <tbody>
            ${previewRowsHtml}
          </tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <div class="section-header">
        <div>
          <h2 class="section-title">Column Schema & Profiling Summary</h2>
          <p class="section-subtitle">Click any column row to inspect its distribution chart above</p>
        </div>
      </div>
      <div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>Column</th>
              <th>Logical Type</th>
              <th>Pandas Dtype</th>
              <th>Non-Null</th>
              <th>Missing</th>
              <th>Unique</th>
              <th>Key Metric</th>
            </tr>
          </thead>
          <tbody>
            ${profile.columns
              .map((col) => {
                const metric =
                  col.logical_type === "numeric" && col.numeric_stats
                    ? `Mean: ${formatNumber(col.numeric_stats.mean)}`
                    : col.top_values?.[0]
                      ? `Top: ${col.top_values[0].value} (${col.top_values[0].count})`
                      : "—";

                return `
                  <tr class="is-clickable ${col.name === activeCol?.name ? "is-row-selected" : ""}" data-action="pick-column" data-col="${escapeHtml(col.name)}">
                    <td title="${escapeHtml(col.name)}"><strong>${escapeHtml(col.name)}</strong></td>
                    <td><span class="type-badge type-${escapeHtml(col.logical_type)}">${escapeHtml(col.logical_type)}</span></td>
                    <td><span class="code-inline">${escapeHtml(col.pandas_dtype)}</span></td>
                    <td>${escapeHtml(col.non_null_count.toLocaleString())}</td>
                    <td>${escapeHtml(col.missing_count.toLocaleString())} (${escapeHtml(col.missing_percentage)}%)</td>
                    <td>${escapeHtml(col.unique_count.toLocaleString())}</td>
                    <td title="${escapeHtml(metric)}">${escapeHtml(metric)}</td>
                  </tr>
                `;
              })
              .join("")}
          </tbody>
        </table>
      </div>
    </section>
  `;

  mountCharts(root, profile, activeCol);
}

function mountCharts(root, profile, activeCol) {
  const missingCanvas = root.querySelector("#di-missing-chart");
  const missingResult = renderMissingValuesChart(missingCanvas, profile.missing_overview);
  if (!missingResult.rendered) {
    root.querySelector("#di-missing-chart-wrap").innerHTML = `<div class="chart-empty">${escapeHtml(missingResult.reason)}</div>`;
  }

  const typesCanvas = root.querySelector("#di-types-chart");
  const typesResult = renderTypeBreakdownChart(typesCanvas, profile.type_breakdown);
  if (!typesResult.rendered) {
    root.querySelector("#di-types-chart-wrap").innerHTML = `<div class="chart-empty">${escapeHtml(typesResult.reason)}</div>`;
  }

  updateDistributionChart(root, activeCol);
}

function updateDistributionChart(root, columnProfile) {
  const wrap = root.querySelector("#di-dist-chart-wrap");
  const statsHost = root.querySelector("#di-col-stats-host");
  if (!wrap || !statsHost) return;

  statsHost.innerHTML = renderColumnStatsHtml(columnProfile);

  let canvas = wrap.querySelector("#di-dist-chart");
  if (!canvas) {
    wrap.innerHTML = `<canvas id="di-dist-chart"></canvas>`;
    canvas = wrap.querySelector("#di-dist-chart");
  }

  const result = renderColumnDistributionChart(canvas, columnProfile);
  if (!result.rendered) {
    destroyChart(canvas);
    wrap.innerHTML = `<div class="chart-empty">${escapeHtml(result.reason)}</div>`;
  }
}

async function loadDatasetDetails(root, datasetId) {
  const requestId = ++diState.detailRequestSeq;
  diState.selectedId = datasetId;
  diState.loadingDetail = true;
  diState.detailError = null;
  diState.preview = null;
  diState.profile = null;
  diState.selectedColumn = null;

  renderDatasetListPanel(root);
  renderDatasetDetailsPanel(root);

  const [previewRes, profileRes] = await Promise.all([
    fetchDatasetPreview(datasetId),
    fetchDatasetProfile(datasetId),
  ]);

  if (requestId !== diState.detailRequestSeq || !root.isConnected) {
    return;
  }

  diState.loadingDetail = false;

  if (!previewRes.ok || !profileRes.ok) {
    diState.detailError = previewRes.error || profileRes.error || "Failed to load dataset profile.";
    renderDatasetDetailsPanel(root);
    return;
  }

  diState.preview = previewRes.data;
  diState.profile = profileRes.data;
  diState.selectedColumn = profileRes.data.columns[0]?.name || null;
  renderDatasetDetailsPanel(root);
}

async function loadDatasets(root, { preferredId = null } = {}) {
  if (diState.loadingList) return;
  diState.loadingList = true;
  diState.listError = null;
  renderDatasetListPanel(root);

  const res = await listDatasets();
  if (!root.isConnected) {
    diState.loadingList = false;
    return;
  }

  diState.loadingList = false;
  if (!res.ok) {
    diState.listError = res.error || "Unable to load datasets from FastAPI.";
    renderDatasetListPanel(root);
    return;
  }

  diState.datasets = res.data.datasets || [];
  const stillExists = diState.datasets.some((d) => d.dataset_id === diState.selectedId);
  const nextId =
    preferredId ||
    (stillExists ? diState.selectedId : diState.datasets[0]?.dataset_id || null);

  if (!nextId) {
    diState.selectedId = null;
    diState.preview = null;
    diState.profile = null;
    diState.selectedColumn = null;
    renderDatasetListPanel(root);
    renderDatasetDetailsPanel(root);
    return;
  }

  renderDatasetListPanel(root);
  if (nextId !== diState.selectedId || !diState.profile || preferredId) {
    await loadDatasetDetails(root, nextId);
  }
}

async function handleUpload(root) {
  if (diState.uploading) return;
  const validationError = validateFileClientSide(diState.pendingFile);
  if (validationError) {
    setAlert("error", validationError);
    renderAlertBanner(root);
    return;
  }

  diState.uploading = true;
  setAlert(null, "");
  renderAlertBanner(root);
  renderUploadPanel(root);

  const res = await uploadDataset(diState.pendingFile);
  if (!root.isConnected) {
    diState.uploading = false;
    return;
  }

  diState.uploading = false;
  if (!res.ok) {
    setAlert("error", res.error || "Dataset upload failed.");
    renderAlertBanner(root);
    renderUploadPanel(root);
    return;
  }

  const uploaded = res.data;
  diState.pendingFile = null;
  setAlert("success", `Uploaded "${uploaded.original_filename}" (${formatBytes(uploaded.size_bytes)}).`);
  renderAlertBanner(root);
  renderUploadPanel(root);
  await loadDatasets(root, { preferredId: uploaded.dataset_id });
}

async function handleDeleteConfirm(root, datasetId) {
  if (diState.deletingId) return;
  diState.deletingId = datasetId;
  renderDatasetListPanel(root);

  const res = await deleteDataset(datasetId);
  if (!root.isConnected) {
    diState.deletingId = null;
    return;
  }

  diState.deletingId = null;
  diState.confirmDeleteId = null;

  if (!res.ok) {
    setAlert("error", res.error || "Failed to delete dataset.");
    renderAlertBanner(root);
    renderDatasetListPanel(root);
    return;
  }

  if (diState.selectedId === datasetId) {
    destroyAllCharts();
    diState.selectedId = null;
    diState.preview = null;
    diState.profile = null;
    diState.selectedColumn = null;
  }

  setAlert("success", "Dataset deleted successfully.");
  renderAlertBanner(root);
  await loadDatasets(root);
}

function bindRootEvents(root) {
  root.addEventListener("click", (event) => {
    const actionEl = event.target.closest("[data-action]");
    if (actionEl) {
      const action = actionEl.dataset.action;
      const id = actionEl.dataset.id;

      if (action === "dismiss-alert") {
        setAlert(null, "");
        renderAlertBanner(root);
      } else if (action === "upload-file") {
        handleUpload(root);
      } else if (action === "clear-file") {
        diState.pendingFile = null;
        renderUploadPanel(root);
      } else if (action === "retry-list") {
        loadDatasets(root);
      } else if (action === "select-dataset" && id) {
        if (id !== diState.selectedId || diState.detailError) {
          diState.confirmDeleteId = null;
          loadDatasetDetails(root, id);
        }
      } else if (action === "prompt-delete" && id) {
        diState.confirmDeleteId = id;
        renderDatasetListPanel(root);
      } else if (action === "cancel-delete") {
        diState.confirmDeleteId = null;
        renderDatasetListPanel(root);
      } else if (action === "confirm-delete" && id) {
        handleDeleteConfirm(root, id);
      } else if (action === "retry-detail" && diState.selectedId) {
        loadDatasetDetails(root, diState.selectedId);
      } else if (action === "pick-column") {
        const colName = actionEl.dataset.col;
        const col = diState.profile?.columns.find((c) => c.name === colName);
        if (col) {
          diState.selectedColumn = colName;
          const select = root.querySelector("#di-column-select");
          if (select) select.value = colName;
          root.querySelectorAll("[data-action='pick-column']").forEach((tr) => {
            tr.classList.toggle("is-row-selected", tr.dataset.col === colName);
          });
          updateDistributionChart(root, col);
        }
      }
      return;
    }

    if (event.target.closest("#di-dropzone") && !diState.uploading) {
      root.querySelector("#di-file-input")?.click();
    }
  });

  root.addEventListener("change", (event) => {
    if (event.target.id === "di-file-input") {
      const file = event.target.files?.[0] || null;
      if (file) {
        const err = validateFileClientSide(file);
        if (err) {
          setAlert("error", err);
          diState.pendingFile = null;
        } else {
          setAlert(null, "");
          diState.pendingFile = file;
        }
        renderAlertBanner(root);
        renderUploadPanel(root);
      }
    } else if (event.target.id === "di-column-select") {
      const colName = event.target.value;
      const col = diState.profile?.columns.find((c) => c.name === colName);
      if (col) {
        diState.selectedColumn = colName;
        root.querySelectorAll("[data-action='pick-column']").forEach((tr) => {
          tr.classList.toggle("is-row-selected", tr.dataset.col === colName);
        });
        updateDistributionChart(root, col);
      }
    }
  });

  root.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    if (event.target.id === "di-dropzone" && !diState.uploading) {
      event.preventDefault();
      root.querySelector("#di-file-input")?.click();
    } else if (event.target.dataset?.action === "select-dataset") {
      event.preventDefault();
      const id = event.target.dataset.id;
      if (id) loadDatasetDetails(root, id);
    }
  });

  root.addEventListener("dragover", (event) => {
    const dropzone = event.target.closest("#di-dropzone");
    if (!dropzone) return;
    event.preventDefault();
    dropzone.classList.add("is-dragover");
  });

  root.addEventListener("dragleave", (event) => {
    const dropzone = event.target.closest("#di-dropzone");
    if (!dropzone) return;
    dropzone.classList.remove("is-dragover");
  });

  root.addEventListener("drop", (event) => {
    const dropzone = event.target.closest("#di-dropzone");
    if (!dropzone || diState.uploading) return;
    event.preventDefault();
    dropzone.classList.remove("is-dragover");
    const file = event.dataTransfer?.files?.[0] || null;
    if (file) {
      const err = validateFileClientSide(file);
      if (err) {
        setAlert("error", err);
        diState.pendingFile = null;
      } else {
        setAlert(null, "");
        diState.pendingFile = file;
      }
      renderAlertBanner(root);
      renderUploadPanel(root);
    }
  });
}

export function renderDataIntelligence(container, state) {
  const existingRoot = container.querySelector("#di-workspace-root");
  if (existingRoot) {
    // Avoid blowing away UI state or charts when main.js triggers periodic health refreshes.
    const offlineBanner = existingRoot.querySelector("#di-offline-notice");
    if (offlineBanner) {
      offlineBanner.hidden = state.connectionState !== "offline";
    }
    return;
  }

  destroyAllCharts();
  container.innerHTML = `
    <div id="di-workspace-root" class="di-root">
      <div id="di-offline-notice" class="di-alert di-alert-warning" ${state.connectionState === "offline" ? "" : "hidden"}>
        <span>Backend API is currently offline. Start Uvicorn on port 8000 to upload or profile datasets.</span>
      </div>
      <div id="di-alert-slot"></div>
      <section class="di-top-grid">
        <div id="di-upload-panel" class="card"></div>
        <div id="di-list-panel" class="card"></div>
      </section>
      <div id="di-detail-panel" class="di-root"></div>
    </div>
  `;

  const root = container.querySelector("#di-workspace-root");
  bindRootEvents(root);
  renderAlertBanner(root);
  renderUploadPanel(root);
  renderDatasetListPanel(root);
  renderDatasetDetailsPanel(root);
  loadDatasets(root);
}

