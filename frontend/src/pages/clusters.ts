import { Chart, registerables } from 'chart.js';
import { api } from '../api';
import { clusterColor, fmt, featureName } from '../utils';
import type { Trader, ClusterProfile } from '../types';

Chart.register(...registerables);

let scatterChart: Chart | null = null;

export async function renderClusters(container: HTMLElement): Promise<void> {
  container.innerHTML = `
    <div class="page-enter">
      <div class="page-header">
        <h2>Cluster Explorer</h2>
        <p class="page-description">Interactive UMAP projection and cluster profiles</p>
      </div>

      <div class="grid-2-1">
        <div class="card">
          <div class="card-header">
            <span class="card-title">UMAP 2D Projection</span>
            <span class="badge badge-primary" id="scatter-count"></span>
          </div>
          <div class="chart-container tall">
            <canvas id="chart-umap"></canvas>
          </div>
        </div>
        <div class="card">
          <div class="card-header">
            <span class="card-title">Cluster Detail</span>
          </div>
          <div id="cluster-detail">
            <div class="empty-state">
              <div class="empty-icon">—</div>
              <p>Click on a cluster in the scatter plot or select from the table below</p>
            </div>
          </div>
        </div>
      </div>

      <div style="margin-top: 24px;">
        <div class="card">
          <div class="card-header">
            <span class="card-title">Cluster Profiles (Mean Feature Values)</span>
          </div>
          <div class="table-container" id="cluster-table-container"></div>
        </div>
      </div>

      <div style="margin-top: 24px;">
        <div class="card">
          <div class="card-header">
            <span class="card-title">Interactive 3D Universe</span>
            <span class="badge badge-primary">Plotly</span>
          </div>
          <div class="iframe-container">
            <iframe src="${api.interactiveUrl('interactive_universe.html')}" title="3D Universe"></iframe>
          </div>
        </div>
      </div>
    </div>
  `;

  const [personas, clusters] = await Promise.all([
    api.personas(),
    api.clusters(),
  ]);

  document.getElementById('scatter-count')!.textContent = `${personas.length} traders`;

  // Build UMAP scatter
  renderUmapScatter(personas, clusters);

  // Build profiles table
  renderClusterTable(clusters);
}

function renderUmapScatter(personas: Trader[], clusters: ClusterProfile[]): void {
  const canvas = document.getElementById('chart-umap') as HTMLCanvasElement;

  // Group data by cluster
  const clusterIds = [...new Set(personas.map(t => t.cluster))].sort((a, b) => a - b);

  const datasets = clusterIds.map(cid => {
    const points = personas.filter(t => t.cluster === cid);
    return {
      label: cid === -1 ? 'Noise' : `Persona ${cid}`,
      data: points.map(t => ({ x: t.umap_x ?? 0, y: t.umap_y ?? 0 })),
      backgroundColor: clusterColor(cid) + (cid === -1 ? '40' : '99'),
      borderColor: clusterColor(cid),
      borderWidth: cid === -1 ? 0 : 0.5,
      pointRadius: cid === -1 ? 2 : 3.5,
      pointHoverRadius: 6,
      _traders: points,
    };
  });

  if (scatterChart) scatterChart.destroy();

  scatterChart = new Chart(canvas, {
    type: 'scatter',
    data: { datasets: datasets as any },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 600 },
      plugins: {
        legend: {
          position: 'top',
          labels: {
            color: '#94a3b8',
            font: { size: 10 },
            boxWidth: 12,
            padding: 8,
            usePointStyle: true,
          },
        },
        tooltip: {
          callbacks: {
            title: (items) => {
              const ds = datasets[items[0].datasetIndex];
              return ds.label;
            },
            label: (item) => {
              const ds = datasets[item.datasetIndex];
              const trader = ds._traders[item.dataIndex];
              const lines = [
                `Trader: ${trader.username ?? trader.trader_id}`,
                `PnL: ${fmt(trader.pnl_percentage, 2)}%`,
              ];
              return lines;
            },
          },
        },
      },
      scales: {
        x: {
          title: { display: true, text: 'UMAP Dimension 1', color: '#64748b' },
          ticks: { color: '#475569', font: { size: 10 } },
          grid: { color: 'rgba(255,255,255,0.03)' },
        },
        y: {
          title: { display: true, text: 'UMAP Dimension 2', color: '#64748b' },
          ticks: { color: '#475569', font: { size: 10 } },
          grid: { color: 'rgba(255,255,255,0.03)' },
        },
      },
      onClick: (_event, elements) => {
        if (elements.length > 0) {
          const dsIdx = elements[0].datasetIndex;
          const clusterId = clusterIds[dsIdx];
          showClusterDetail(clusterId, clusters, personas);
        }
      },
    },
  });
}

function showClusterDetail(
  clusterId: number,
  clusters: ClusterProfile[],
  personas: Trader[]
): void {
  const detailEl = document.getElementById('cluster-detail')!;
  const profile = clusters.find(c => c.cluster === clusterId);
  const members = personas.filter(t => t.cluster === clusterId);

  const featureKeys = [
    'pnl_percentage', 'client_deals_count', 'incoming_calls_count',
    'answered_calls_count', 'position_abs_avg', 'position_reversal',
    'broken_position_count', 'news_reaction', 'news_vote_accuracy',
    'disposition_coef', 'holding_asymmetry', 'entry_quality'
  ];

  detailEl.innerHTML = `
    <div style="margin-bottom: 12px;">
      <span class="cluster-dot" style="background: ${clusterColor(clusterId)};"></span>
      <strong style="font-size: 16px;">${clusterId === -1 ? 'Noise / Outliers' : `Persona ${clusterId}`}</strong>
    </div>
    <div class="stat-grid" style="grid-template-columns: 1fr 1fr;">
      <div class="stat-card" style="padding: 12px 14px;">
        <div class="stat-label">Population</div>
        <div class="stat-value" style="font-size: 20px;">${members.length}</div>
        <div class="stat-detail">${(members.length / personas.length * 100).toFixed(1)}% of total</div>
      </div>
      <div class="stat-card" style="padding: 12px 14px;">
        <div class="stat-label">Avg PnL %</div>
        <div class="stat-value" style="font-size: 20px; ${(profile?.pnl_percentage ?? 0) >= 0 ? 'color: var(--success)' : 'color: var(--danger)'}">
          ${profile ? fmt(profile.pnl_percentage, 2) : '—'}%
        </div>
      </div>
    </div>
    <div style="margin-top: 12px;">
      <div class="card-title" style="margin-bottom: 8px;">Feature Means</div>
      ${profile ? featureKeys.map(k => `
        <div style="display: flex; justify-content: space-between; padding: 4px 0; border-bottom: 1px solid var(--border);">
          <span style="color: var(--text-secondary); font-size: 12px;">${featureName(k)}</span>
          <span style="font-family: var(--font-mono); font-size: 12px;">${fmt(profile[k], 3)}</span>
        </div>
      `).join('') : '<p style="color: var(--text-muted);">No profile data</p>'}
    </div>
  `;
}

function renderClusterTable(clusters: ClusterProfile[]): void {
  const container = document.getElementById('cluster-table-container')!;
  const featureKeys = Object.keys(clusters[0] || {}).filter(k => k !== 'cluster');

  container.innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Cluster</th>
          ${featureKeys.map(k => `<th>${featureName(k)}</th>`).join('')}
        </tr>
      </thead>
      <tbody>
        ${clusters.map(c => `
          <tr style="cursor: pointer;" data-cluster="${c.cluster}">
            <td>
              <span class="cluster-dot" style="background: ${clusterColor(c.cluster)};"></span>
              ${c.cluster === -1 ? 'Noise' : `P${c.cluster}`}
            </td>
            ${featureKeys.map(k => `<td>${fmt(c[k], 2)}</td>`).join('')}
          </tr>
        `).join('')}
      </tbody>
    </table>
  `;

  // Click rows to show detail
  container.querySelectorAll('tr[data-cluster]').forEach(row => {
    row.addEventListener('click', () => {
      const cid = Number((row as HTMLElement).dataset.cluster);
      api.personas().then(personas => showClusterDetail(cid, clusters, personas));
    });
  });
}
