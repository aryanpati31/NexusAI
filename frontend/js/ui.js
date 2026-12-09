/**
 * Shared DOM & escaping helpers for safe UI rendering.
 */

export function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function statusMeta(status) {
  if (status === "active") {
    return { label: "Active", tagClass: "nav-tag-active" };
  }
  if (status === "in_progress") {
    return { label: "Milestone 1.2", tagClass: "nav-tag-progress" };
  }
  return { label: "Planned", tagClass: "nav-tag-planned" };
}

export function renderKpiCard({ label, value, meta }) {
  return `
    <article class="card">
      <div class="kpi-label">${escapeHtml(label)}</div>
      <div class="kpi-value">${escapeHtml(value)}</div>
      <div class="kpi-meta">${escapeHtml(meta)}</div>
    </article>
  `;
}

