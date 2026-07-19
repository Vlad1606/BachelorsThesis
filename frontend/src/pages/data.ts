/** Raw Data Explorer Page — Sortable, filterable, paginated table */

import { api } from '../api';
import { clusterColor, fmt, featureName } from '../utils';
import type { Trader } from '../types';

const PAGE_SIZE = 50;
const DISPLAY_COLS: (keyof Trader)[] = [
  'trader_id', 'username', 'room_id', 'cluster', 'pnl_percentage',
  'client_deals_count', 'incoming_calls_count', 'answered_calls_count',
  'position_abs_avg', 'position_reversal', 'broken_position_count',
  'news_reaction', 'news_vote_accuracy', 'disposition_coef',
  'holding_asymmetry', 'entry_quality',
];

let allData: Trader[] = [];
let filteredData: Trader[] = [];
let sortCol: keyof Trader = 'trader_id';
let sortAsc = true;
let page = 0;

export async function renderData(container: HTMLElement): Promise<void> {
  container.innerHTML = `
    <div class="page-enter">
      <div class="page-header">
        <h2>Raw Data Explorer</h2>
        <p class="page-description">Full trader personas dataset — sort, filter, and export</p>
      </div>
      <div class="card">
        <div class="row" style="margin-bottom:16px;flex-wrap:wrap;gap:12px">
          <div class="search-wrapper flex-1" style="min-width:240px">
            <span class="search-icon">/</span>
            <input type="text" class="search-input" id="data-filter" placeholder="Filter by username, trader ID…" />
          </div>
          <select id="cluster-filter" class="search-input" style="width:auto;padding-left:14px;max-width:180px">
            <option value="">All Clusters</option>
          </select>
          <button class="btn" id="btn-export">Export CSV</button>
        </div>
        <div class="table-container" id="data-table"></div>
        <div class="pagination" id="data-pagination"></div>
      </div>
    </div>
  `;

  allData = await api.personas();
  filteredData = [...allData];

  // Populate cluster filter
  const clusterSelect = document.getElementById('cluster-filter') as HTMLSelectElement;
  const clusterIds = [...new Set(allData.map(t => t.cluster))].sort((a, b) => a - b);
  clusterIds.forEach(c => {
    const opt = document.createElement('option');
    opt.value = String(c);
    opt.textContent = c === -1 ? 'Noise' : `Persona ${c}`;
    clusterSelect.appendChild(opt);
  });

  // Event listeners
  document.getElementById('data-filter')!.addEventListener('input', applyFilters);
  clusterSelect.addEventListener('change', applyFilters);
  document.getElementById('btn-export')!.addEventListener('click', exportCSV);

  renderTable();
}

function applyFilters(): void {
  const q = (document.getElementById('data-filter') as HTMLInputElement).value.trim().toLowerCase();
  const clusterVal = (document.getElementById('cluster-filter') as HTMLSelectElement).value;

  filteredData = allData.filter(t => {
    if (clusterVal !== '' && t.cluster !== Number(clusterVal)) return false;
    if (q) {
      const match =
        String(t.trader_id).includes(q) ||
        String(t.user_id).includes(q) ||
        (t.username?.toLowerCase().includes(q) ?? false);
      if (!match) return false;
    }
    return true;
  });

  page = 0;
  renderTable();
}

function renderTable(): void {
  // Sort
  const sorted = [...filteredData].sort((a, b) => {
    const va = a[sortCol]; const vb = b[sortCol];
    if (va == null && vb == null) return 0;
    if (va == null) return 1;
    if (vb == null) return -1;
    const cmp = typeof va === 'string' ? va.localeCompare(vb as string) : (va as number) - (vb as number);
    return sortAsc ? cmp : -cmp;
  });

  const totalPages = Math.ceil(sorted.length / PAGE_SIZE);
  const pageData = sorted.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);

  const tableEl = document.getElementById('data-table')!;
  tableEl.innerHTML = `
    <table>
      <thead><tr>
        ${DISPLAY_COLS.map(col => `
          <th data-col="${col}" class="${sortCol === col ? (sortAsc ? 'sort-asc' : 'sort-desc') : ''}">
            ${featureName(col)}
          </th>
        `).join('')}
      </tr></thead>
      <tbody>
        ${pageData.map(t => `<tr>
          ${DISPLAY_COLS.map(col => {
            if (col === 'cluster') {
              return `<td><span class="cluster-dot" style="background:${clusterColor(t.cluster)}"></span>${t.cluster===-1?'Noise':`P${t.cluster}`}</td>`;
            }
            if (col === 'pnl_percentage') {
              return `<td style="${(t.pnl_percentage??0)>=0?'color:var(--success)':'color:var(--danger)'}">${fmt(t.pnl_percentage,2)}%</td>`;
            }
            const v = t[col];
            return `<td>${typeof v === 'number' ? fmt(v, 2) : (v ?? '—')}</td>`;
          }).join('')}
        </tr>`).join('')}
      </tbody>
    </table>
  `;

  // Sort click handlers
  tableEl.querySelectorAll('th[data-col]').forEach(th => {
    th.addEventListener('click', () => {
      const col = (th as HTMLElement).dataset.col as keyof Trader;
      if (sortCol === col) { sortAsc = !sortAsc; } else { sortCol = col; sortAsc = true; }
      renderTable();
    });
  });

  // Pagination
  const pagEl = document.getElementById('data-pagination')!;
  pagEl.innerHTML = `
    <button id="pg-prev" ${page === 0 ? 'disabled' : ''}>← Prev</button>
    <span class="page-info">Page ${page + 1} of ${totalPages || 1} (${sorted.length} rows)</span>
    <button id="pg-next" ${page >= totalPages - 1 ? 'disabled' : ''}>Next →</button>
  `;

  document.getElementById('pg-prev')?.addEventListener('click', () => { if (page > 0) { page--; renderTable(); } });
  document.getElementById('pg-next')?.addEventListener('click', () => { if (page < totalPages - 1) { page++; renderTable(); } });
}

function exportCSV(): void {
  const header = DISPLAY_COLS.join(',');
  const rows = filteredData.map(t => DISPLAY_COLS.map(c => {
    const v = t[c];
    return v == null ? '' : String(v);
  }).join(','));
  const csv = [header, ...rows].join('\n');
  const blob = new Blob([csv], { type: 'text/csv' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = 'personas_export.csv'; a.click();
  URL.revokeObjectURL(url);
}
