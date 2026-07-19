

import { Chart, registerables } from 'chart.js';
import { api } from '../api';
import { clusterColor, fmt } from '../utils';
import type { Trader } from '../types';

Chart.register(...registerables);

export async function renderBias(container: HTMLElement): Promise<void> {
  container.innerHTML = `
    <div class="page-enter">
      <div class="page-header">
        <h2>Bias Analysis</h2>
        <p class="page-description">Behavioral bias metrics: Disposition Effect, Holding Asymmetry, Entry Quality</p>
      </div>
      <div id="bias-content">
        <div class="loading-screen" style="height: 300px;"><div class="loading-spinner"></div></div>
      </div>
    </div>
  `;

  const personas = await api.personas();
  const hasBias = personas.some(t => (t.disposition_coef != null && t.disposition_coef !== 0));
  const contentEl = document.getElementById('bias-content')!;

  if (!hasBias) {
    contentEl.innerHTML = `
      <div class="card"><div class="empty-state"><div class="empty-icon">—</div>
        <p>Bias metrics not populated. Run the analysis pipeline with bias modules to see distributions.</p>
      </div></div>
      <div style="margin-top:24px"><div class="card"><div class="card-header"><span class="card-title">Per-Cluster Bias Averages</span></div>
        ${biasTable(personas)}</div></div>`;
    return;
  }

  const dispVals = personas.map(t => t.disposition_coef).filter((v): v is number => v != null && v !== 0);
  const holdVals = personas.map(t => t.holding_asymmetry).filter((v): v is number => v != null && v !== 0 && v < 10);
  const eqVals = personas.map(t => t.entry_quality).filter((v): v is number => v != null && v !== 0 && Math.abs(v) < 50);

  const avg = (a: number[]) => a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0;
  const med = (a: number[]) => { const s = [...a].sort((x,y)=>x-y); const m=Math.floor(s.length/2); return s.length%2?s[m]:(s[m-1]+s[m])/2; };

  contentEl.innerHTML = `
    <div class="stat-grid">
      <div class="stat-card" style="--accent:var(--info)"><div class="stat-label">Avg Disposition Coef</div><div class="stat-value" style="font-size:20px">${fmt(avg(dispVals),3)}</div><div class="stat-detail">&gt; 0.05 = Bias</div></div>
      <div class="stat-card" style="--accent:var(--warning)"><div class="stat-label">Median Hold Asymmetry</div><div class="stat-value" style="font-size:20px">${fmt(med(holdVals),2)}</div><div class="stat-detail">&gt; 1.0 = Holds losers longer</div></div>
      <div class="stat-card" style="--accent:var(--success)"><div class="stat-label">Avg Entry Quality</div><div class="stat-value" style="font-size:20px">${fmt(avg(eqVals),4)}</div><div class="stat-detail">Positive = good timing</div></div>
    </div>
    <div class="grid-3">
      <div class="card"><div class="card-header"><span class="card-title">Disposition</span></div><div class="chart-container"><canvas id="ch-disp"></canvas></div></div>
      <div class="card"><div class="card-header"><span class="card-title">Hold Asymmetry</span></div><div class="chart-container"><canvas id="ch-hold"></canvas></div></div>
      <div class="card"><div class="card-header"><span class="card-title">Entry Quality</span></div><div class="chart-container"><canvas id="ch-eq"></canvas></div></div>
    </div>
    <div style="margin-top:24px"><div class="card"><div class="card-header"><span class="card-title">Per-Cluster Bias Averages</span></div>${biasTable(personas)}</div></div>
    <div style="margin-top:24px"><div class="card"><div class="card-header"><span class="card-title">Disposition vs PnL</span></div><div class="chart-container tall"><canvas id="ch-bscatter"></canvas></div></div></div>
  `;

  histogram('ch-disp', dispVals, '#38bdf8', 30);
  histogram('ch-hold', holdVals, '#fbbf24', 30);
  histogram('ch-eq', eqVals, '#34d399', 30);

  const sd = personas.filter(t => t.disposition_coef != null && t.pnl_percentage != null && t.disposition_coef !== 0);
  const cids = [...new Set(sd.map(d => d.cluster))].sort((a,b)=>a-b);
  new Chart(document.getElementById('ch-bscatter') as HTMLCanvasElement, {
    type: 'scatter',
    data: { datasets: cids.map(c => ({ label: c===-1?'Noise':`P${c}`, data: sd.filter(t=>t.cluster===c).map(t=>({x:t.disposition_coef!,y:t.pnl_percentage!})), backgroundColor: clusterColor(c)+'80', pointRadius: 3 })) },
    options: { responsive:true, maintainAspectRatio:false, plugins:{legend:{display:false}}, scales:{ x:{title:{display:true,text:'Disposition',color:'#64748b'},ticks:{color:'#475569'},grid:{color:'rgba(255,255,255,0.03)'}}, y:{title:{display:true,text:'PnL %',color:'#64748b'},ticks:{color:'#475569'},grid:{color:'rgba(255,255,255,0.03)'}} } },
  });
}

function histogram(id: string, vals: number[], color: string, bins: number) {
  if (!vals.length) return;
  const mn = Math.min(...vals), mx = Math.max(...vals), bw = (mx-mn)/bins||1;
  const bk = new Array(bins).fill(0);
  vals.forEach(v => { bk[Math.min(Math.floor((v-mn)/bw), bins-1)]++; });
  new Chart(document.getElementById(id) as HTMLCanvasElement, {
    type:'bar', data:{ labels: bk.map((_,i)=>(mn+i*bw).toFixed(2)), datasets:[{data:bk,backgroundColor:color+'60',borderColor:color,borderWidth:1,borderRadius:2}] },
    options:{ responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false}},scales:{x:{ticks:{color:'#475569',font:{size:9},maxTicksLimit:10},grid:{display:false}},y:{ticks:{color:'#475569'},grid:{color:'rgba(255,255,255,0.03)'}}} },
  });
}

function biasTable(personas: Trader[]): string {
  const cids = [...new Set(personas.map(t=>t.cluster))].sort((a,b)=>a-b);
  const rows = cids.map(c => {
    const m = personas.filter(t=>t.cluster===c);
    const a = (k: keyof Trader) => { const v=m.map(t=>t[k] as number).filter(v=>v!=null); return v.length?v.reduce((s,x)=>s+x,0)/v.length:0; };
    return `<tr><td><span class="cluster-dot" style="background:${clusterColor(c)}"></span>${c===-1?'Noise':`P${c}`}</td><td>${m.length}</td><td>${fmt(a('disposition_coef'),3)}</td><td>${fmt(a('holding_asymmetry'),2)}</td><td>${fmt(a('entry_quality'),4)}</td><td style="${a('pnl_percentage')>=0?'color:var(--success)':'color:var(--danger)'}">${fmt(a('pnl_percentage'),2)}%</td></tr>`;
  }).join('');
  return `<div class="table-container"><table><thead><tr><th>Cluster</th><th>Count</th><th>Disposition</th><th>Hold Asym</th><th>Entry Qual</th><th>PnL %</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}
