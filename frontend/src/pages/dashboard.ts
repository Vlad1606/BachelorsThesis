import { Chart, registerables } from 'chart.js';
import { api } from '../api';
import { clusterColor, fmt, featureName } from '../utils';

Chart.register(...registerables);

export async function renderDashboard(container: HTMLElement): Promise<void> {
  container.innerHTML = `
    <div class="page-enter">
      <div class="page-header">
        <h2>Dashboard</h2>
        <p class="page-description">Overview of persona analysis results</p>
      </div>
      <div class="stat-grid" id="hero-stats"></div>
      <div class="grid-2">
        <div class="card">
          <div class="card-header">
            <span class="card-title">Cluster Distribution</span>
          </div>
          <div class="chart-container">
            <canvas id="chart-cluster-dist"></canvas>
          </div>
        </div>
        <div class="card">
          <div class="card-header">
            <span class="card-title">Feature Importance (XGBoost)</span>
          </div>
          <div class="chart-container">
            <canvas id="chart-feature-imp"></canvas>
          </div>
        </div>
      </div>
      <div style="margin-top: 24px;">
        <div class="card">
          <div class="card-header">
            <span class="card-title">Persona Report</span>
          </div>
          <div class="report-content" id="report-content">
            <div class="loading-screen" style="height:200px;">
              <div class="loading-spinner"></div>
            </div>
          </div>
        </div>
      </div>
    </div>
  `;

  // Fetch data in parallel
  const [stats, features, report] = await Promise.all([
    api.stats(),
    api.features(),
    api.report(),
  ]);

  // Summary statistics
  const heroEl = document.getElementById('hero-stats')!;
  heroEl.innerHTML = `
    <div class="stat-card" style="--accent: var(--primary);">
      <div class="stat-label">Total Traders</div>
      <div class="stat-value">${fmt(stats.total_traders)}</div>
    </div>
    <div class="stat-card" style="--accent: var(--success);">
      <div class="stat-label">Personas Found</div>
      <div class="stat-value">${stats.cluster_count}</div>
    </div>
    <div class="stat-card" style="--accent: var(--warning);">
      <div class="stat-label">Noise / Outliers</div>
      <div class="stat-value">${fmt(stats.noise_count)}</div>
      <div class="stat-detail">${stats.noise_pct}% of population</div>
    </div>
    <div class="stat-card" style="--accent: var(--info);">
      <div class="stat-label">Top Feature Driver</div>
      <div class="stat-value" style="font-size: 18px;">${stats.top_feature ? featureName(stats.top_feature) : '—'}</div>
    </div>
  `;

  // Cluster distribution chart
  const distEntries = Object.entries(stats.cluster_distribution)
    .sort((a, b) => Number(a[0]) - Number(b[0]));
  const distLabels = distEntries.map(([k]) => Number(k) === -1 ? 'Noise' : `P${k}`);
  const distValues = distEntries.map(([, v]) => v);
  const distColors = distEntries.map(([k]) => clusterColor(Number(k)));

  new Chart(document.getElementById('chart-cluster-dist') as HTMLCanvasElement, {
    type: 'bar',
    data: {
      labels: distLabels,
      datasets: [{
        data: distValues,
        backgroundColor: distColors.map(c => c + '99'),
        borderColor: distColors,
        borderWidth: 1,
        borderRadius: 4,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            title: (items) => {
              const idx = items[0].dataIndex;
              const key = distEntries[idx][0];
              return Number(key) === -1 ? 'Noise / Outliers' : `Persona ${key}`;
            },
            label: (item) => `${item.raw} traders`,
          },
        },
      },
      scales: {
        x: {
          ticks: { color: '#64748b', font: { size: 11 } },
          grid: { display: false },
        },
        y: {
          ticks: { color: '#64748b', font: { size: 11 } },
          grid: { color: 'rgba(255,255,255,0.04)' },
        },
      },
    },
  });

  // Feature importance chart
  const sortedFeatures = [...features].sort((a, b) => b.Importance - a.Importance);
  new Chart(document.getElementById('chart-feature-imp') as HTMLCanvasElement, {
    type: 'bar',
    data: {
      labels: sortedFeatures.map(f => featureName(f.Feature)),
      datasets: [{
        data: sortedFeatures.map(f => f.Importance),
        backgroundColor: 'rgba(91, 143, 168, 0.6)',
        borderColor: '#5b8fa8',
        borderWidth: 1,
        borderRadius: 4,
      }],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (item) => `Importance: ${(item.raw as number).toFixed(4)}`,
          },
        },
      },
      scales: {
        x: {
          ticks: { color: '#64748b', font: { size: 11 } },
          grid: { color: 'rgba(255,255,255,0.04)' },
        },
        y: {
          ticks: { color: '#94a3b8', font: { size: 11 } },
          grid: { display: false },
        },
      },
    },
  });

  // Report
  const reportEl = document.getElementById('report-content')!;
  reportEl.innerHTML = report.html;
}
