/**
 * Reusable dark-theme Chart.js helpers aligned with NexusAI backend chart payloads.
 */

const activeCharts = new Set();

const THEME = {
  textPrimary: "#f1f5f9",
  textSecondary: "#94a3b8",
  gridLine: "rgba(148, 163, 184, 0.12)",
  tooltipBg: "#0e1420",
  tooltipBorder: "rgba(148, 163, 184, 0.25)",
  accentIndigo: "rgba(99, 102, 241, 0.78)",
  accentIndigoBorder: "#818cf8",
  accentCyan: "rgba(56, 189, 248, 0.78)",
  accentCyanBorder: "#38bdf8",
  accentAmber: "rgba(245, 158, 11, 0.78)",
  accentAmberBorder: "#f59e0b",
  accentEmerald: "rgba(16, 185, 129, 0.78)",
  accentPurple: "rgba(168, 85, 247, 0.78)",
};

function getChartConstructor() {
  return typeof globalThis !== "undefined" && typeof globalThis.Chart === "function"
    ? globalThis.Chart
    : null;
}

function baseChartOptions({ xTitle = "", yTitle = "", horizontal = false } = {}) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    animation: { duration: 220 },
    plugins: {
      legend: {
        display: false,
      },
      tooltip: {
        backgroundColor: THEME.tooltipBg,
        titleColor: THEME.textPrimary,
        bodyColor: THEME.textSecondary,
        borderColor: THEME.tooltipBorder,
        borderWidth: 1,
        padding: 10,
      },
    },
    scales: {
      x: {
        ticks: { color: THEME.textSecondary, maxRotation: horizontal ? 0 : 35 },
        grid: { color: horizontal ? THEME.gridLine : "transparent" },
        title: {
          display: Boolean(xTitle),
          text: xTitle,
          color: THEME.textSecondary,
        },
        beginAtZero: horizontal,
      },
      y: {
        ticks: { color: THEME.textSecondary },
        grid: { color: horizontal ? "transparent" : THEME.gridLine },
        title: {
          display: Boolean(yTitle),
          text: yTitle,
          color: THEME.textSecondary,
        },
        beginAtZero: !horizontal,
      },
    },
  };
}

export function destroyChart(canvas) {
  const ChartCtor = getChartConstructor();
  if (!canvas || !ChartCtor) {
    return;
  }

  const existing = typeof ChartCtor.getChart === "function" ? ChartCtor.getChart(canvas) : null;
  if (existing) {
    activeCharts.delete(existing);
    existing.destroy();
  }
}

export function destroyAllCharts() {
  for (const chart of activeCharts) {
    chart.destroy();
  }
  activeCharts.clear();
}

function createOrReplaceChart(canvas, config) {
  const ChartCtor = getChartConstructor();
  if (!ChartCtor) {
    return { rendered: false, chart: null, reason: "Chart.js is not loaded." };
  }
  if (!canvas || typeof canvas.getContext !== "function") {
    return { rendered: false, chart: null, reason: "Target canvas element is invalid." };
  }

  destroyChart(canvas);
  const instance = new ChartCtor(canvas.getContext("2d"), config);
  activeCharts.add(instance);
  return { rendered: true, chart: instance, reason: null };
}

function isValidSeries(labels, values) {
  return (
    Array.isArray(labels) &&
    Array.isArray(values) &&
    labels.length > 0 &&
    labels.length === values.length
  );
}

/**
 * Render a numeric histogram from backend ChartSeries ({ chart_type: "histogram", labels, counts }).
 */
export function renderHistogramChart(canvas, chartSeries, options = {}) {
  const labels = chartSeries?.labels;
  const counts = chartSeries?.counts;
  if (!isValidSeries(labels, counts)) {
    destroyChart(canvas);
    return { rendered: false, chart: null, reason: "No histogram data available." };
  }

  const chartOptions = baseChartOptions({
    xTitle: options.xTitle || "Value Range",
    yTitle: options.yTitle || "Row Count",
  });

  return createOrReplaceChart(canvas, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: options.label || "Frequency",
          data: counts,
          backgroundColor: THEME.accentIndigo,
          borderColor: THEME.accentIndigoBorder,
          borderWidth: 1,
          borderRadius: 4,
          barPercentage: 0.96,
          categoryPercentage: 0.96,
        },
      ],
    },
    options: chartOptions,
  });
}

/**
 * Render a horizontal categorical frequency chart from ChartSeries ({ chart_type: "bar", labels, counts }).
 */
export function renderCategoricalChart(canvas, chartSeries, options = {}) {
  const labels = chartSeries?.labels;
  const counts = chartSeries?.counts;
  if (!isValidSeries(labels, counts)) {
    destroyChart(canvas);
    return { rendered: false, chart: null, reason: "No categorical frequency data available." };
  }

  const chartOptions = baseChartOptions({
    xTitle: options.xTitle || "Row Count",
    yTitle: options.yTitle || "",
    horizontal: true,
  });
  chartOptions.indexAxis = "y";

  return createOrReplaceChart(canvas, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: options.label || "Count",
          data: counts,
          backgroundColor: THEME.accentCyan,
          borderColor: THEME.accentCyanBorder,
          borderWidth: 1,
          borderRadius: 4,
        },
      ],
    },
    options: chartOptions,
  });
}

/**
 * Render missing-value percentages per column from MissingValueOverview.
 */
export function renderMissingValuesChart(canvas, missingOverview, options = {}) {
  const labels = missingOverview?.labels;
  const percentages = missingOverview?.missing_percentages;
  const rawCounts = missingOverview?.missing_counts || [];

  if (!isValidSeries(labels, percentages)) {
    destroyChart(canvas);
    return { rendered: false, chart: null, reason: "No missing-value data available." };
  }

  const chartOptions = baseChartOptions({
    xTitle: options.xTitle || "Column",
    yTitle: options.yTitle || "Missing (%)",
  });
  chartOptions.scales.y.suggestedMax = 100;
  chartOptions.plugins.tooltip.callbacks = {
    label(context) {
      const pct = context.parsed?.y ?? 0;
      const count = rawCounts[context.dataIndex];
      return count !== undefined ? `${pct}% (${count} missing)` : `${pct}%`;
    },
  };

  return createOrReplaceChart(canvas, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Missing %",
          data: percentages,
          backgroundColor: THEME.accentAmber,
          borderColor: THEME.accentAmberBorder,
          borderWidth: 1,
          borderRadius: 4,
        },
      ],
    },
    options: chartOptions,
  });
}

/**
 * Dispatch to histogram or categorical chart based on a ColumnProfile payload.
 */
export function renderColumnDistributionChart(canvas, columnProfile, options = {}) {
  const series = columnProfile?.chart;
  if (!series) {
    destroyChart(canvas);
    return { rendered: false, chart: null, reason: "No distribution chart for this column." };
  }

  if (series.chart_type === "histogram") {
    return renderHistogramChart(canvas, series, {
      xTitle: columnProfile.name,
      ...options,
    });
  }
  return renderCategoricalChart(canvas, series, {
    yTitle: columnProfile.name,
    ...options,
  });
}

/**
 * Render column logical-type breakdown from LogicalTypeBreakdown ({ labels, counts }).
 */
export function renderTypeBreakdownChart(canvas, typeBreakdown) {
  const labels = typeBreakdown?.labels;
  const counts = typeBreakdown?.counts;
  if (!isValidSeries(labels, counts)) {
    destroyChart(canvas);
    return { rendered: false, chart: null, reason: "No column type data available." };
  }

  return createOrReplaceChart(canvas, {
    type: "doughnut",
    data: {
      labels,
      datasets: [
        {
          data: counts,
          backgroundColor: [
            THEME.accentIndigo,
            THEME.accentCyan,
            THEME.accentEmerald,
            THEME.accentPurple,
          ],
          borderColor: "#131b2b",
          borderWidth: 2,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 220 },
      plugins: {
        legend: {
          position: "bottom",
          labels: { color: THEME.textSecondary, padding: 14 },
        },
        tooltip: {
          backgroundColor: THEME.tooltipBg,
          titleColor: THEME.textPrimary,
          bodyColor: THEME.textSecondary,
          borderColor: THEME.tooltipBorder,
          borderWidth: 1,
        },
      },
    },
  });
}

