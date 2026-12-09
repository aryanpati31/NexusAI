/**
 * Application bootstrap: builds sidebar, manages live health polling, and wires routing.
 */

import { fetchHealth } from "./api.js";
import { CONFIG, NAV_SECTIONS } from "./config.js";
import { getRouteFromHash, renderRoute } from "./router.js";
import { escapeHtml } from "./ui.js";

const state = {
  connectionState: "checking",
  latencyMs: null,
  connectionError: null,
  health: null,
  currentRoute: "overview",
};

const elements = {
  sidebar: document.getElementById("sidebar"),
  sidebarNav: document.getElementById("sidebar-nav"),
  sidebarBackdrop: document.getElementById("sidebar-backdrop"),
  openBtn: document.getElementById("sidebar-open-btn"),
  closeBtn: document.getElementById("sidebar-close-btn"),
  viewTitle: document.getElementById("view-title"),
  viewSubtitle: document.getElementById("view-subtitle"),
  connectionBadge: document.getElementById("connection-badge"),
  connectionText: document.getElementById("connection-text"),
  connectionLatency: document.getElementById("connection-latency"),
  refreshHealthBtn: document.getElementById("refresh-health-btn"),
  apiDocsLink: document.getElementById("api-docs-link"),
  workspace: document.getElementById("workspace"),
};

function renderSidebar(navigateTo) {
  elements.sidebarNav.innerHTML = NAV_SECTIONS.map(
    (section) => `
      <div>
        <div class="nav-group-title">${escapeHtml(section.title)}</div>
        <ul class="nav-list">
          ${section.items
            .map(
              (item) => `
              <li>
                <button class="nav-item" type="button" data-route="${escapeHtml(item.id)}">
                  <span class="nav-item-label">${escapeHtml(item.label)}</span>
                  <span class="nav-tag nav-tag-${escapeHtml(item.badgeTone)}">${escapeHtml(item.badge)}</span>
                </button>
              </li>
            `
            )
            .join("")}
        </ul>
      </div>
    `
  ).join("");

  elements.sidebarNav.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      navigateTo(btn.dataset.route);
      setSidebarOpen(false);
    });
  });
}

function setSidebarOpen(isOpen) {
  elements.sidebar.classList.toggle("is-open", isOpen);
  elements.sidebarBackdrop.classList.toggle("is-visible", isOpen);
}

function updateConnectionBadge() {
  const badge = elements.connectionBadge;
  badge.classList.remove("status-online", "status-offline", "status-checking");

  if (state.connectionState === "online") {
    badge.classList.add("status-online");
    elements.connectionText.textContent = "API Online";
    elements.connectionLatency.textContent = `${state.latencyMs} ms`;
  } else if (state.connectionState === "offline") {
    badge.classList.add("status-offline");
    elements.connectionText.textContent = "API Offline";
    elements.connectionLatency.textContent = "";
  } else {
    badge.classList.add("status-checking");
    elements.connectionText.textContent = "Checking API...";
    elements.connectionLatency.textContent = "";
  }
}

function navigateTo(routeId) {
  state.currentRoute = routeId;
  if (window.location.hash !== `#${routeId}`) {
    window.location.hash = routeId;
  }
  renderRoute(routeId, elements, state, navigateTo);
}

async function refreshHealth() {
  const result = await fetchHealth();
  if (result.ok) {
    state.connectionState = "online";
    state.latencyMs = result.latencyMs;
    state.connectionError = null;
    state.health = result.data;
  } else {
    state.connectionState = "offline";
    state.latencyMs = null;
    state.connectionError = result.error;
    state.health = null;
  }

  updateConnectionBadge();
  renderRoute(state.currentRoute, elements, state, navigateTo);
}

function init() {
  elements.apiDocsLink.href = CONFIG.DOCS_URL;
  renderSidebar(navigateTo);

  elements.openBtn.addEventListener("click", () => setSidebarOpen(true));
  elements.closeBtn.addEventListener("click", () => setSidebarOpen(false));
  elements.sidebarBackdrop.addEventListener("click", () => setSidebarOpen(false));
  elements.refreshHealthBtn.addEventListener("click", refreshHealth);

  window.addEventListener("hashchange", () => {
    const route = getRouteFromHash();
    state.currentRoute = route;
    renderRoute(route, elements, state, navigateTo);
  });

  state.currentRoute = getRouteFromHash();
  updateConnectionBadge();
  renderRoute(state.currentRoute, elements, state, navigateTo);

  refreshHealth();
  setInterval(refreshHealth, CONFIG.HEALTH_POLL_INTERVAL_MS);
}

init();

