/**
 * Frontend configuration and module navigation registry.
 */

export const CONFIG = {
  API_BASE_URL: "https://nexusai-yqgk.onrender.com/api/v1",
  DOCS_URL: "https://nexusai-yqgk.onrender.com/docs",
  HEALTH_POLL_INTERVAL_MS: 15000,
  REQUEST_TIMEOUT_MS: 4500,
  MAX_UPLOAD_SIZE_MB: 25,
};

export const NAV_SECTIONS = [
  {
    title: "Platform",
    items: [
      {
        id: "overview",
        label: "Overview",
        subtitle: "Centralized architecture and live service telemetry",
        badge: "Live",
        badgeTone: "active",
      },
    ],
  },
  {
    title: "Workspaces",
    items: [
      {
        id: "data-intelligence",
        label: "Data Intelligence",
        subtitle: "Dataset ingestion, automated profiling, and EDA charts",
        badge: "Live",
        badgeTone: "active",
      },
      {
        id: "machine-learning",
        label: "Machine Learning",
        subtitle: "Scikit-learn training, evaluation, comparison & inference",
        badge: "Live",
        badgeTone: "active",
      },
    ],
  },
];

export const DEFAULT_MODULES = [
  {
    id: "data-intelligence",
    name: "Data Science & Analytics",
    status: "active",
    description: "Dataset ingestion, automated profiling, missingness, and EDA charts.",
  },
  {
    id: "machine-learning",
    name: "Machine Learning Engine",
    status: "active",
    description: "Tabular training, evaluation, model comparison, and live inference.",
  },
];

