/**
 * Lightweight client-side hash router for switching between NexusAI modules.
 */

import { destroyAllCharts } from "./charts.js";
import { NAV_SECTIONS } from "./config.js";
import { renderDataIntelligence } from "./modules/data_intelligence.js";
import { renderMlEngine } from "./modules/ml_engine.js";
import { renderOverview } from "./modules/overview.js";

const ALL_ITEMS = NAV_SECTIONS.flatMap((section) => section.items);
let lastRenderedRoute = null;

export function getRouteFromHash() {
  const raw = window.location.hash.replace(/^#/, "").trim();
  const match = ALL_ITEMS.find((item) => item.id === raw);
  return match ? match.id : "overview";
}

export function renderRoute(routeId, elements, state, navigateTo) {
  const activeItem = ALL_ITEMS.find((item) => item.id === routeId) || ALL_ITEMS[0];

  const currentHash = window.location.hash.replace(/^#/, "").trim();
  if ((routeId !== activeItem.id || (currentHash && currentHash !== activeItem.id)) && currentHash !== activeItem.id) {
    window.location.hash = activeItem.id;
  }

  if (lastRenderedRoute && lastRenderedRoute !== activeItem.id) {
    destroyAllCharts();
  }
  lastRenderedRoute = activeItem.id;

  elements.viewTitle.textContent = activeItem.label;
  elements.viewSubtitle.textContent = activeItem.subtitle;

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.route === activeItem.id);
  });

  if (activeItem.id === "data-intelligence") {
    renderDataIntelligence(elements.workspace, state, navigateTo);
  } else if (activeItem.id === "machine-learning") {
    renderMlEngine(elements.workspace, state, navigateTo);
  } else {
    renderOverview(elements.workspace, state, navigateTo);
  }
}

