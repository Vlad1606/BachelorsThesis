/** Pipeline Execution Page — Configure and run analysis from the dashboard */

import { api } from '../api';
import { navigate } from '../router';
import type { PipelineConfig, PipelineStatusResponse } from '../types';

let pollTimer: ReturnType<typeof setInterval> | null = null;

export async function renderPipeline(container: HTMLElement): Promise<void> {
  container.innerHTML = `
    <div class="page-enter">
      <div class="page-header">
        <h2>Run Pipeline</h2>
        <p class="page-description">Configure and execute the persona analysis pipeline</p>
      </div>

      <div class="grid-2-1">
        <div class="card">
          <div class="card-header">
            <span class="card-title">Pipeline Configuration</span>
            <span class="badge badge-primary" id="pipeline-badge">Idle</span>
          </div>

          <form id="pipeline-form" class="pipeline-form">
            <div class="form-group">
              <label class="form-label" for="cfg-level">Analysis Level</label>
              <select id="cfg-level" class="form-select">
                <option value="trader" selected>Trader (per-session snapshot)</option>
                <option value="user">User (aggregated cross-session)</option>
              </select>
              <span class="form-hint">Trader mode analyzes each session independently. User mode aggregates a participant's history.</span>
            </div>

            <div class="form-group">
              <label class="form-label" for="cfg-algo">Clustering Algorithm</label>
              <select id="cfg-algo" class="form-select">
                <option value="hdbscan" selected>HDBSCAN (density-based, auto-K)</option>
                <option value="kmeans">K-Means (optimized K via silhouette)</option>
              </select>
            </div>

            <div class="form-row" id="kmeans-opts" style="display:none">
              <div class="form-group">
                <label class="form-label" for="cfg-kmin">K-Min</label>
                <input type="number" id="cfg-kmin" class="form-input" value="3" min="2" max="50" />
              </div>
              <div class="form-group">
                <label class="form-label" for="cfg-kmax">K-Max</label>
                <input type="number" id="cfg-kmax" class="form-input" value="20" min="2" max="50" />
              </div>
            </div>

            <div class="form-group">
              <label class="form-label" for="cfg-rooms">Room IDs <span class="form-optional">(optional)</span></label>
              <input type="text" id="cfg-rooms" class="form-input" placeholder="e.g. 101,102,103 — leave empty for all" />
              <span class="form-hint">Comma-separated. Leave empty to process all available rooms.</span>
            </div>

            <div class="form-actions">
              <button type="submit" class="btn btn-primary btn-lg" id="btn-run">
                <span id="btn-run-text">Run Analysis</span>
              </button>
              <button type="button" class="btn" id="btn-reload">Reload Data</button>
            </div>
          </form>
        </div>

        <div class="card">
          <div class="card-header">
            <span class="card-title">Status</span>
            <span id="elapsed" class="badge badge-primary" style="display:none"></span>
          </div>
          <div id="status-content">
            <div class="empty-state" style="padding:24px">
              <div class="empty-icon">—</div>
              <p>Configure the pipeline and click Run to start analysis.</p>
            </div>
          </div>
        </div>
      </div>

      <div style="margin-top:24px">
        <div class="card">
          <div class="card-header">
            <span class="card-title">Pipeline Output</span>
            <button class="btn" id="btn-clear-log" style="font-size:11px;padding:4px 10px">Clear</button>
          </div>
          <div class="pipeline-log" id="pipeline-log">
            <span class="log-placeholder">Pipeline output will appear here…</span>
          </div>
        </div>
      </div>
    </div>
  `;

  // Event listeners
  const form = document.getElementById('pipeline-form') as HTMLFormElement;
  const algoSelect = document.getElementById('cfg-algo') as HTMLSelectElement;
  const kmeansOpts = document.getElementById('kmeans-opts')!;
  const btnRun = document.getElementById('btn-run') as HTMLButtonElement;
  const btnRunText = document.getElementById('btn-run-text')!;
  const btnReload = document.getElementById('btn-reload') as HTMLButtonElement;
  const btnClearLog = document.getElementById('btn-clear-log')!;
  const logEl = document.getElementById('pipeline-log')!;
  const badge = document.getElementById('pipeline-badge')!;
  const elapsedEl = document.getElementById('elapsed')!;
  const statusEl = document.getElementById('status-content')!;

  // Toggle K-Means options
  algoSelect.addEventListener('change', () => {
    kmeansOpts.style.display = algoSelect.value === 'kmeans' ? 'flex' : 'none';
  });

  // Clear log
  btnClearLog.addEventListener('click', () => {
    logEl.innerHTML = '<span class="log-placeholder">Pipeline output will appear here…</span>';
  });

  // Reload data
  btnReload.addEventListener('click', async () => {
    btnReload.disabled = true;
    btnReload.textContent = 'Reloading…';
    try {
      const res = await api.reload();
      const msg = res.reloaded
        ? `Reloaded ${res.traders_loaded} traders (${res.data_level} level)`
        : 'No data found to reload';
      statusEl.innerHTML = `
        <div class="status-box status-completed">
          <div class="status-indicator"></div>
          <span>${msg}</span>
        </div>`;
    } catch (err) {
      statusEl.innerHTML = `
        <div class="status-box status-error">
          <div class="status-indicator"></div>
          <span>Reload failed: ${err}</span>
        </div>`;
    }
    btnReload.disabled = false;
    btnReload.textContent = 'Reload Data';
  });

  // Submit form
  form.addEventListener('submit', async (e) => {
    e.preventDefault();

    const config: PipelineConfig = {
      level: (document.getElementById('cfg-level') as HTMLSelectElement).value as 'trader' | 'user',
      clustering_algo: algoSelect.value as 'hdbscan' | 'kmeans',
    };

    const roomsVal = (document.getElementById('cfg-rooms') as HTMLInputElement).value.trim();
    if (roomsVal) config.room_ids = roomsVal;

    if (config.clustering_algo === 'kmeans') {
      config.k_min = parseInt((document.getElementById('cfg-kmin') as HTMLInputElement).value);
      config.k_max = parseInt((document.getElementById('cfg-kmax') as HTMLInputElement).value);
    }

    try {
      await api.runPipeline(config);
      setRunningUI(true);
      logEl.innerHTML = '';
      startPolling(logEl, badge, elapsedEl, statusEl, btnRun, btnRunText);
    } catch (err) {
      statusEl.innerHTML = `
        <div class="status-box status-error">
          <div class="status-indicator"></div>
          <span>${err}</span>
        </div>`;
    }
  });

  // Check if already running on page load
  try {
    const status = await api.pipelineStatus();
    if (status.status === 'running') {
      setRunningUI(true);
      startPolling(logEl, badge, elapsedEl, statusEl, btnRun, btnRunText);
    } else if (status.status === 'completed' || status.status === 'error') {
      renderStatus(status, badge, elapsedEl, statusEl);
      if (status.log) logEl.textContent = status.log;
    }
  } catch {
    // API might not have pipeline status yet
  }

  function setRunningUI(running: boolean) {
    btnRun.disabled = running;
    btnRunText.textContent = running ? 'Running…' : 'Run Analysis';
    if (running) {
      badge.textContent = 'Running';
      badge.className = 'badge badge-warning';
      elapsedEl.style.display = 'inline-flex';
    }
  }
}

function startPolling(
  logEl: HTMLElement,
  badge: HTMLElement,
  elapsedEl: HTMLElement,
  statusEl: HTMLElement,
  btnRun: HTMLButtonElement,
  btnRunText: HTMLElement,
) {
  if (pollTimer) clearInterval(pollTimer);

  let lastLogLen = 0;

  pollTimer = setInterval(async () => {
    try {
      const status = await api.pipelineStatus();
      renderStatus(status, badge, elapsedEl, statusEl);

      // Append new log content
      if (status.log.length > lastLogLen) {
        const newContent = status.log.slice(lastLogLen);
        logEl.textContent = (logEl.textContent === '' ? '' : logEl.textContent) + newContent;
        lastLogLen = status.log.length;
        // Auto-scroll
        logEl.scrollTop = logEl.scrollHeight;
      }

      if (status.status !== 'running') {
        if (pollTimer) clearInterval(pollTimer);
        pollTimer = null;
        btnRun.disabled = false;
        btnRunText.textContent = 'Run Analysis';
        elapsedEl.style.display = 'none';

        if (status.status === 'completed') {
          // Show a success action
          statusEl.innerHTML += `
            <div style="margin-top:12px;display:flex;gap:8px">
              <button class="btn btn-primary" id="btn-view-results">View Results</button>
            </div>`;
          document.getElementById('btn-view-results')?.addEventListener('click', () => {
            navigate('/');
          });
        }
      }
    } catch {
      // Keep polling
    }
  }, 2000);
}

function renderStatus(
  status: PipelineStatusResponse,
  badge: HTMLElement,
  elapsedEl: HTMLElement,
  statusEl: HTMLElement,
) {
  const statusClass = `status-${status.status}`;
  const labels: Record<string, string> = {
    idle: 'Idle',
    running: 'Running',
    completed: 'Completed',
    error: 'Error',
  };

  badge.textContent = labels[status.status] || status.status;
  badge.className = `badge ${
    status.status === 'running' ? 'badge-warning' :
    status.status === 'completed' ? 'badge-success' :
    status.status === 'error' ? 'badge-danger' : 'badge-primary'
  }`;

  if (status.elapsed_seconds) {
    elapsedEl.textContent = `${status.elapsed_seconds}s`;
    elapsedEl.style.display = 'inline-flex';
  } else if (status.started_at && status.finished_at) {
    const dur = Math.round(status.finished_at - status.started_at);
    elapsedEl.textContent = `${dur}s`;
    elapsedEl.style.display = 'inline-flex';
  }

  const configSummary = status.config
    ? `Level: ${status.config.level || 'trader'} | Algo: ${status.config.clustering_algo || 'hdbscan'}${status.config.room_ids ? ` | Rooms: ${status.config.room_ids}` : ''}`
    : '';

  statusEl.innerHTML = `
    <div class="status-box ${statusClass}">
      <div class="status-indicator"></div>
      <div>
        <div style="font-weight:600;font-size:13px">${labels[status.status]}</div>
        ${configSummary ? `<div style="font-size:11px;color:var(--text-muted);margin-top:2px">${configSummary}</div>` : ''}
        ${status.error ? `<div style="font-size:11px;color:var(--danger);margin-top:4px">${status.error}</div>` : ''}
      </div>
    </div>`;
}
