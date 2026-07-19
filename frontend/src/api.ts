const API_BASE = '/api';

async function fetchJSON<T>(path: string): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`);
  if (!res.ok) {
    throw new Error(`API error ${res.status}: ${res.statusText}`);
  }
  return res.json() as Promise<T>;
}

async function postJSON<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ error: res.statusText }));
    throw new Error(err.error || `API error ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  stats:      ()              => fetchJSON<import('./types').StatsResponse>('/stats'),
  personas:   (cluster?: number) => {
    const q = cluster !== undefined ? `?cluster=${cluster}` : '';
    return fetchJSON<import('./types').Trader[]>(`/personas${q}`);
  },
  clusters:   ()              => fetchJSON<import('./types').ClusterProfile[]>('/clusters'),
  features:   ()              => fetchJSON<import('./types').FeatureImportance[]>('/features'),
  report:     ()              => fetchJSON<import('./types').ReportResponse>('/report'),
  rules:      ()              => fetchJSON<import('./types').RulesResponse>('/rules'),
  audit:      ()              => fetchJSON<import('./types').AuditResponse>('/audit'),
  trader:     (id: number)    => fetchJSON<import('./types').TraderResponse>(`/trader/${id}`),
  search:     (q: string)     => fetchJSON<import('./types').Trader[]>(`/search?q=${encodeURIComponent(q)}`),

  // Pipeline execution
  runPipeline: (config: import('./types').PipelineConfig) =>
    postJSON<{ message: string; config: import('./types').PipelineConfig }>('/run', config),
  pipelineStatus: () => fetchJSON<import('./types').PipelineStatusResponse>('/run/status'),
  reload:     () => postJSON<import('./types').ReloadResponse>('/reload'),

  plotUrl:    (name: string)  => `${API_BASE}/plots/${name}`,
  interactiveUrl: (name: string) => `${API_BASE}/interactive/${name}`,
};
