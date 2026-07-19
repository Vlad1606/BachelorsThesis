/** Trader Lookup Page — Search, scorecard, radar comparison */

import { Chart, registerables } from 'chart.js';
import { api } from '../api';
import { clusterColor, fmt, featureName, debounce } from '../utils';
import type { Trader, ClusterProfile } from '../types';

Chart.register(...registerables);

let radarChart: Chart | null = null;

export async function renderTrader(container: HTMLElement, params?: Record<string, string>): Promise<void> {
  container.innerHTML = `
    <div class="page-enter">
      <div class="page-header">
        <h2>Trader Lookup</h2>
        <p class="page-description">Search by trader ID, user ID, or username</p>
      </div>
      <div class="card" style="margin-bottom:24px">
        <div class="search-wrapper">
          <span class="search-icon">/</span>
          <input type="text" class="search-input" id="trader-search" placeholder="Search trader ID, user ID, or username…" autocomplete="off" />
        </div>
        <div id="search-results" style="margin-top:12px"></div>
      </div>
      <div id="trader-detail"></div>
    </div>
  `;

  const searchInput = document.getElementById('trader-search') as HTMLInputElement;
  const resultsEl = document.getElementById('search-results')!;

  const doSearch = debounce(async (q: string) => {
    if (!q || q.length < 1) { resultsEl.innerHTML = ''; return; }
    try {
      const results = await api.search(q);
      if (!results.length) {
        resultsEl.innerHTML = '<p style="color:var(--text-muted);font-size:13px;">No traders found</p>';
        return;
      }
      resultsEl.innerHTML = `<div class="table-container"><table><thead><tr><th>Trader ID</th><th>Username</th><th>Room</th><th>Cluster</th><th>PnL %</th></tr></thead><tbody>
        ${results.slice(0, 20).map(t => `
          <tr style="cursor:pointer" data-tid="${t.trader_id}">
            <td>${t.trader_id}</td>
            <td>${t.username ?? t.user_id}</td>
            <td>${t.room_id}</td>
            <td><span class="cluster-dot" style="background:${clusterColor(t.cluster)}"></span>P${t.cluster}</td>
            <td style="${(t.pnl_percentage??0)>=0?'color:var(--success)':'color:var(--danger)'}">${fmt(t.pnl_percentage,2)}%</td>
          </tr>
        `).join('')}
      </tbody></table></div>`;

      resultsEl.querySelectorAll('tr[data-tid]').forEach(row => {
        row.addEventListener('click', () => {
          const tid = Number((row as HTMLElement).dataset.tid);
          loadTrader(tid);
        });
      });
    } catch { resultsEl.innerHTML = ''; }
  }, 300);

  searchInput.addEventListener('input', () => doSearch(searchInput.value.trim()));

  // If navigated with an ID param
  if (params?.id) {
    searchInput.value = params.id;
    loadTrader(Number(params.id));
  }
}

async function loadTrader(traderId: number): Promise<void> {
  const detailEl = document.getElementById('trader-detail')!;
  detailEl.innerHTML = '<div class="loading-screen" style="height:200px"><div class="loading-spinner"></div></div>';

  try {
    const data = await api.trader(traderId);
    const t = data.trader;
    const ca = data.cluster_average;
    renderTraderDetail(detailEl, t, ca);
  } catch {
    detailEl.innerHTML = '<div class="card"><div class="empty-state"><div class="empty-icon">—</div><p>Trader not found</p></div></div>';
  }
}

function renderTraderDetail(el: HTMLElement, t: Trader, ca: ClusterProfile | null): void {
  const features = ['pnl_percentage','client_deals_count','incoming_calls_count','answered_calls_count','position_abs_avg','position_reversal','broken_position_count','news_reaction','news_vote_accuracy','disposition_coef','holding_asymmetry','entry_quality'];

  el.innerHTML = `
    <div class="grid-2-1">
      <div class="card">
        <div class="card-header">
          <span class="card-title">Trader Scorecard</span>
          <span class="badge badge-primary">ID: ${t.trader_id}</span>
        </div>
        <div class="stat-grid" style="grid-template-columns:repeat(3,1fr)">
          <div class="stat-card" style="padding:12px 14px;--accent:var(--primary)">
            <div class="stat-label">Username</div>
            <div class="stat-value" style="font-size:16px">${t.username ?? t.user_id}</div>
          </div>
          <div class="stat-card" style="padding:12px 14px;--accent:${clusterColor(t.cluster)}">
            <div class="stat-label">Persona</div>
            <div class="stat-value" style="font-size:18px;color:${clusterColor(t.cluster)}">${t.cluster===-1?'Noise':`P${t.cluster}`}</div>
          </div>
          <div class="stat-card" style="padding:12px 14px;--accent:${(t.pnl_percentage??0)>=0?'var(--success)':'var(--danger)'}">
            <div class="stat-label">PnL %</div>
            <div class="stat-value" style="font-size:18px;${(t.pnl_percentage??0)>=0?'color:var(--success)':'color:var(--danger)'}">${fmt(t.pnl_percentage,2)}%</div>
          </div>
        </div>
        <div style="margin-top:16px">
          <div class="card-title" style="margin-bottom:8px">All Metrics</div>
          ${features.map(k => `
            <div style="display:flex;justify-content:space-between;padding:5px 0;border-bottom:1px solid var(--border)">
              <span style="color:var(--text-secondary);font-size:12px">${featureName(k)}</span>
              <span style="font-family:var(--font-mono);font-size:12px">${fmt(t[k] as number,4)}</span>
            </div>
          `).join('')}
        </div>
      </div>
      <div class="card">
        <div class="card-header"><span class="card-title">vs Cluster Average</span></div>
        <div class="radar-container"><canvas id="radar-chart"></canvas></div>
      </div>
    </div>
  `;

  // Radar chart
  if (ca) {
    const radarFeatures = features.filter(f => (ca[f] ?? 0) !== 0 || (t[f] as number ?? 0) !== 0);
    const labels = radarFeatures.map(f => featureName(f));
    const traderVals = radarFeatures.map(f => Math.abs(t[f] as number ?? 0));
    const clusterVals = radarFeatures.map(f => Math.abs(ca[f] ?? 0));
    const maxVals = radarFeatures.map((_, i) => Math.max(traderVals[i], clusterVals[i], 0.001));
    const tNorm = traderVals.map((v, i) => v / maxVals[i]);
    const cNorm = clusterVals.map((v, i) => v / maxVals[i]);

    if (radarChart) radarChart.destroy();
    radarChart = new Chart(document.getElementById('radar-chart') as HTMLCanvasElement, {
      type: 'radar',
      data: {
        labels,
        datasets: [
          { label: 'Trader', data: tNorm, borderColor: '#5b8fa8', backgroundColor: 'rgba(91,143,168,0.15)', pointRadius: 3 },
          { label: 'Cluster Avg', data: cNorm, borderColor: '#34d399', backgroundColor: 'rgba(52,211,153,0.1)', pointRadius: 3 },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: true,
        plugins: { legend: { labels: { color: '#94a3b8', font: { size: 11 } } } },
        scales: { r: { angleLines: { color: 'rgba(255,255,255,0.06)' }, grid: { color: 'rgba(255,255,255,0.06)' }, ticks: { display: false }, pointLabels: { color: '#94a3b8', font: { size: 10 } } } },
      },
    });
  }
}
