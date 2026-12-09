/**
 * Placeholder views for upcoming AI modules across Phases 2-7.
 */

import { DEFAULT_MODULES } from "../config.js";
import { escapeHtml, statusMeta } from "../ui.js";

export function renderPlaceholderModule(container, moduleId, state, navigateTo) {
  const modules = state.health?.modules || DEFAULT_MODULES;
  const mod = modules.find((item) => item.id === moduleId) || {
    id: moduleId,
    name: moduleId,
    phase: 2,
    status: "planned",
    description: "Scheduled in the NexusAI roadmap.",
  };

  const meta = statusMeta(mod.status);
  const features = [
    {
      title: "Dedicated FastAPI Router",
      desc: `Versioned REST endpoints under /api/v1/${mod.id} with Pydantic schemas.`,
    },
    {
      title: "Modular Python Service",
      desc: "Isolated AI/ML business logic with automated pytest coverage.",
    },
    {
      title: "Interactive Dashboard View",
      desc: "Purpose-built controls, diagnostics tables, and Chart.js visualizations.",
    },
  ];

  container.innerHTML = `
    <section class="card hero-placeholder">
      <div class="module-card-top">
        <span class="phase-chip">PHASE ${escapeHtml(mod.phase)}</span>
        <span class="nav-tag ${meta.tagClass}">${escapeHtml(meta.label)}</span>
      </div>
      <div>
        <h2 class="section-title" style="font-size: 20px; margin-bottom: 6px;">
          ${escapeHtml(mod.name)}
        </h2>
        <p class="module-desc">${escapeHtml(mod.description)}</p>
      </div>
      <p class="module-desc">
        This module placeholder is registered in the centralized navigation shell and ready for its dedicated phase.
      </p>
      <ul class="feature-list">
        ${features
          .map(
            (feat) => `
            <li class="feature-item">
              <div class="feature-item-title">${escapeHtml(feat.title)}</div>
              <div class="feature-item-desc">${escapeHtml(feat.desc)}</div>
            </li>
          `
          )
          .join("")}
      </ul>
      <div>
        <button id="back-overview-btn" class="btn btn-secondary btn-sm" type="button">
          Back to Platform Overview
        </button>
      </div>
    </section>
  `;

  container
    .querySelector("#back-overview-btn")
    ?.addEventListener("click", () => navigateTo("overview"));
}

