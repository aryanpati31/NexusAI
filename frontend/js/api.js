/**
 * Centralized HTTP client for communicating with the FastAPI backend.
 */

import { CONFIG } from "./config.js";

const DEFAULT_API_ORIGIN = "https://nexusai-yqgk.onrender.com";
const UPLOAD_AND_PROFILE_TIMEOUT_MS = 30000;

export function getApiBaseUrl() {
  const configured =
    (typeof window !== "undefined" && window.NEXUS_API_BASE_URL) ||
    CONFIG.API_BASE_URL ||
    `${DEFAULT_API_ORIGIN}/api/v1`;

  const trimmed = String(configured).replace(/\/+$/, "");
  return trimmed.endsWith("/api/v1") ? trimmed : `${trimmed}/api/v1`;
}

function extractErrorMessage(payload, response) {
  if (payload?.error?.message) {
    return payload.error.message;
  }
  if (Array.isArray(payload?.detail)) {
    const messages = payload.detail
      .map((item) => item?.msg)
      .filter(Boolean);
    if (messages.length > 0) {
      return messages.join("; ");
    }
  }
  if (typeof payload?.detail === "string" && payload.detail.trim()) {
    return payload.detail;
  }
  return `HTTP ${response.status} ${response.statusText}`.trim();
}

export async function apiRequest(path, options = {}) {
  const { timeoutMs = CONFIG.REQUEST_TIMEOUT_MS, headers = {}, ...fetchOptions } = options;
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
  const start = performance.now();

  const requestHeaders = {
    Accept: "application/json",
    ...headers,
  };

  // Let the browser generate the multipart boundary automatically for FormData.
  if (fetchOptions.body instanceof FormData) {
    delete requestHeaders["Content-Type"];
    delete requestHeaders["content-type"];
  }

  try {
    const response = await fetch(`${getApiBaseUrl()}${path}`, {
      ...fetchOptions,
      signal: controller.signal,
      headers: requestHeaders,
    });

    const latencyMs = Math.round(performance.now() - start);
    const payload = await response.json().catch(() => null);

    if (!response.ok) {
      return {
        ok: false,
        status: response.status,
        latencyMs,
        data: null,
        error: extractErrorMessage(payload, response),
        errorCode: payload?.error?.code || null,
      };
    }

    return {
      ok: true,
      status: response.status,
      latencyMs,
      data: payload,
      error: null,
      errorCode: null,
    };
  } catch (err) {
    const latencyMs = Math.round(performance.now() - start);
    const message =
      err.name === "AbortError"
        ? "Backend request timed out."
        : "Unable to reach FastAPI backend.";
    return {
      ok: false,
      status: 0,
      latencyMs,
      data: null,
      error: message,
      errorCode: err.name === "AbortError" ? "REQUEST_TIMEOUT" : "NETWORK_ERROR",
    };
  } finally {
    clearTimeout(timeoutId);
  }
}

export function fetchHealth() {
  return apiRequest("/health");
}

export function uploadDataset(file) {
  if (!file) {
    return Promise.resolve({
      ok: false,
      status: 0,
      latencyMs: 0,
      data: null,
      error: "Please select a CSV file to upload.",
      errorCode: "NO_FILE_SELECTED",
    });
  }

  const formData = new FormData();
  formData.append("file", file);

  return apiRequest("/datasets", {
    method: "POST",
    body: formData,
    timeoutMs: UPLOAD_AND_PROFILE_TIMEOUT_MS,
  });
}

export function listDatasets() {
  return apiRequest("/datasets");
}

export function getDataset(datasetId) {
  return apiRequest(`/datasets/${encodeURIComponent(datasetId)}`);
}

export function fetchDatasetPreview(datasetId) {
  return apiRequest(`/datasets/${encodeURIComponent(datasetId)}/preview`);
}

export function fetchDatasetProfile(datasetId) {
  return apiRequest(`/datasets/${encodeURIComponent(datasetId)}/profile`, {
    timeoutMs: UPLOAD_AND_PROFILE_TIMEOUT_MS,
  });
}

export function deleteDataset(datasetId) {
  return apiRequest(`/datasets/${encodeURIComponent(datasetId)}`, {
    method: "DELETE",
  });
}

function jsonRequest(path, method, payload, timeoutMs = CONFIG.REQUEST_TIMEOUT_MS) {
  return apiRequest(path, {
    method,
    timeoutMs,
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
  });
}

export function fetchMlAlgorithms() {
  return apiRequest("/ml/algorithms");
}

export function inspectMlTarget(payload) {
  return jsonRequest("/ml/inspect-target", "POST", payload, UPLOAD_AND_PROFILE_TIMEOUT_MS);
}

export function trainMlModel(payload) {
  return jsonRequest("/ml/train", "POST", payload, UPLOAD_AND_PROFILE_TIMEOUT_MS);
}

export function listMlModels() {
  return apiRequest("/ml/models");
}

export function getMlModel(modelId) {
  return apiRequest(`/ml/models/${encodeURIComponent(modelId)}`);
}

export function predictWithModel(modelId, payload) {
  return jsonRequest(
    `/ml/models/${encodeURIComponent(modelId)}/predict`,
    "POST",
    payload,
    UPLOAD_AND_PROFILE_TIMEOUT_MS
  );
}

export function compareMlModels(payload) {
  return jsonRequest("/ml/compare", "POST", payload);
}

export function deleteMlModel(modelId) {
  return apiRequest(`/ml/models/${encodeURIComponent(modelId)}`, {
    method: "DELETE",
  });
}

