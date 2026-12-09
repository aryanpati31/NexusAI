/**
 * Platform Overview view showing live FastAPI telemetry and module roadmap.
 */

import { CONFIG, DEFAULT_MODULES } from "../config.js";
import { escapeHtml, renderKpiCard, statusMeta } from "../ui.js";

export function renderOverview(container, state, navigateTo) {
  const health = state.health;
  const isOnline = state.connectionState === "online" && health;
  const modules = isOnline ? health.modules : DEFAULT_MODULES;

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
      label: "Platform Modules",
      value: `${modules.length} Domains`,
      meta: "Phase 1 Foundation Active",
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
            <h2 class="section-title">Next Milestone: Data Intelligence</h2>
            <p class="section-subtitle">Milestone 1.2 unlocks interactive EDA</p>
          </div>
          <span class="nav-tag nav-tag-progress">Up Next</span>
        </div>
        <p class="module-desc" style="margin-bottom: 16px;">
          The core FastAPI foundation, configuration loader, logging, CORS middleware, and dark dashboard shell are ready. Next, we will build dataset upload, local file storage, Pandas profiling, and Chart.js visualizations.
        </p>
        <button id="goto-data-intel-btn" class="btn btn-primary" type="button">
          Preview Data Intelligence Module
        </button>
      </div>
    </section>

    <section>
      <div class="section-header">
        <div>
          <h2 class="section-title">NexusAI Architecture Modules</h2>
          <p class="section-subtitle">Ten integrated AI & Data Science domains across eight development phases</p>
        </div>
      </div>
      <div class="module-grid">
        ${modules
          .map((mod) => {
            const meta = statusMeta(mod.status);
            return `
              <article class="card card-interactive" data-module-id="${escapeHtml(mod.id)}" tabindex="0" role="button">
                <div class="module-card-top">
                  <span class="phase-chip">PHASE ${escapeHtml(mod.phase)}</span>
                  <span class="nav-tag ${meta.tagClass}">${escapeHtml(meta.label)}</span>
                </div>
                <h3 class="module-title">${escapeHtml(mod.name)}</h3>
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

