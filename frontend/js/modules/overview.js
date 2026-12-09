/**
 * Platform Overview view showing live FastAPI telemetry and active workspaces.
 */

import { CONFIG, DEFAULT_MODULES } from "../config.js";
import { escapeHtml, renderKpiCard, statusMeta } from "../ui.js";

const ACTIVE_WORKSPACE_IDS = new Set(["data-intelligence", "machine-learning"]);

export function renderOverview(container, state, navigateTo) {
  const health = state.health;
  const isOnline = state.connectionState === "online" && health;
  const rawModules = isOnline ? health.modules : DEFAULT_MODULES;
  const modules = rawModules.filter(
    (mod) => ACTIVE_WORKSPACE_IDS.has(mod.id) && mod.status === "active"
  );
  const visibleModules = modules.length > 0 ? modules : DEFAULT_MODULES;

  const kpis = [
    {
      label: "Backend Status",
      value: isOnline ? "Online" : state.connectionState === "checking" ? "Checking" : "Offline",
      meta: isOnline ? `${state.latencyMs} ms response` : state.connectionError || "Start Uvicorn on port 8000",
    },
    {
      label: "API Version",
      value: isOnline ? `${health.api_version} (${health.version})` : "v1 (0.1.0)",
      meta: isOnline ? `Environment: ${health.environment}` : "Strict REST separation",
    },
    {
      label: "Runtime Stack",
      value: isOnline ? `Python ${health.python_version}` : "Python 3.12",
      meta: "FastAPI + Vanilla JS",
    },
    {
      label: "Active Workspaces",
      value: `${visibleModules.length} Modules`,
      meta: "Data Intelligence & Machine Learning",
    },
  ];

  const telemetryRows = isOnline
    ? [
        ["Service Name", health.app_name],
        ["Health Endpoint", `${CONFIG.API_BASE_URL}/health`],
        ["Status", health.status],
        ["Python Runtime", health.python_version],
        ["Last Checked (UTC)", new Date(health.timestamp_utc).toISOString()],
      ]
    : [
        ["Health Endpoint", `${CONFIG.API_BASE_URL}/health`],
        ["Connection", state.connectionError || "Not connected"],
        ["Start Backend", "python -m uvicorn backend.main:app --reload"],
      ];

  container.innerHTML = `
    <section class="kpi-grid" aria-label="Platform Metrics">
      ${kpis.map(renderKpiCard).join("")}
    </section>

    <section class="two-col-grid">
      <div class="card">
        <div class="section-header">
          <div>
            <h2 class="section-title">Live Backend Telemetry</h2>
            <p class="section-subtitle">Real-time verification of FastAPI REST communication</p>
          </div>
          <span class="nav-tag ${isOnline ? "nav-tag-active" : "nav-tag-planned"}">
            ${isOnline ? "Connected" : "Disconnected"}
          </span>
        </div>
        <div class="telemetry-list">
          ${telemetryRows
            .map(
              ([key, val]) => `
              <div class="telemetry-row">
                <span class="telemetry-key">${escapeHtml(key)}</span>
                <span class="telemetry-val">${escapeHtml(val)}</span>
              </div>
            `
            )
            .join("")}
        </div>
      </div>

      <div class="card">
        <div class="section-header">
          <div>
            <h2 class="section-title">Active Workspaces</h2>
            <p class="section-subtitle">Data Intelligence & Machine Learning Engine are live</p>
          </div>
          <span class="nav-tag nav-tag-active">Ready</span>
        </div>
        <p class="module-desc" style="margin-bottom: 16px;">
          Upload and profile CSV datasets in Data Intelligence, then reuse them directly in the Machine Learning Engine to train Scikit-learn pipelines, inspect metrics and feature importance, compare models, and run live predictions.
        </p>
        <div class="ml-pill-row">
          <button id="goto-data-intel-btn" class="btn btn-secondary btn-sm" type="button">
            Open Data Intelligence
          </button>
          <button id="goto-ml-engine-btn" class="btn btn-primary btn-sm" type="button">
            Open Machine Learning Engine
          </button>
        </div>
      </div>
    </section>

    <section>
      <div class="section-header">
        <div>
          <h2 class="section-title">NexusAI Workspaces</h2>
          <p class="section-subtitle">Available Data Science and Machine Learning modules</p>
        </div>
      </div>
      <div class="module-grid">
        ${visibleModules
          .map((mod) => {
            const meta = statusMeta(mod.status);
            return `
              <article class="card card-interactive" data-module-id="${escapeHtml(mod.id)}" tabindex="0" role="button">
                <div class="module-card-top">
                  <h3 class="module-title" style="margin-bottom: 0;">${escapeHtml(mod.name)}</h3>
                  <span class="nav-tag ${meta.tagClass}">${escapeHtml(meta.label)}</span>
                </div>
                <p class="module-desc">${escapeHtml(mod.description)}</p>
              </article>
            `;
          })
          .join("")}
      </div>
    </section>
  `;

  const gotoBtn = container.querySelector("#goto-data-intel-btn");
  if (gotoBtn) {
    gotoBtn.addEventListener("click", () => navigateTo("data-intelligence"));
  }

  const gotoMlBtn = container.querySelector("#goto-ml-engine-btn");
  if (gotoMlBtn) {
    gotoMlBtn.addEventListener("click", () => navigateTo("machine-learning"));
  }

  container.querySelectorAll("[data-module-id]").forEach((card) => {
    const activate = () => navigateTo(card.dataset.moduleId);
    card.addEventListener("click", activate);
    card.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        activate();
      }
    });
  });
}

