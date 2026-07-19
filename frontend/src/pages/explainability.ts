/** Explainability Page — SHAP, Decision Tree, Feature Audit */

import { api } from '../api';

export async function renderExplainability(container: HTMLElement): Promise<void> {
  container.innerHTML = `
    <div class="page-enter">
      <div class="page-header">
        <h2>Explainability</h2>
        <p class="page-description">SHAP feature attribution, decision tree rules, and feature quality audit</p>
      </div>
      <div id="explain-content">
        <div class="loading-screen" style="height:300px"><div class="loading-spinner"></div></div>
      </div>
    </div>
  `;

  const [rules, audit] = await Promise.all([api.rules(), api.audit()]);
  const el = document.getElementById('explain-content')!;

  el.innerHTML = `
    <div class="grid-2">
      <div class="card">
        <div class="card-header"><span class="card-title">SHAP Feature Impact</span><span class="badge badge-primary">XGBoost</span></div>
        <img class="plot-image" src="${api.plotUrl('shap_summary.png')}" alt="SHAP Summary" />
      </div>
      <div class="card">
        <div class="card-header"><span class="card-title">Decision Tree Surrogate</span><span class="badge badge-warning">Max Depth 3</span></div>
        <img class="plot-image" src="${api.plotUrl('decision_tree.png')}" alt="Decision Tree" />
      </div>
    </div>

    <div style="margin-top:24px" class="grid-2">
      <div class="card">
        <div class="card-header"><span class="card-title">Decision Rules</span></div>
        <div class="code-block">${escapeHtml(rules.rules)}</div>
      </div>
      <div class="card">
        <div class="card-header"><span class="card-title">Feature Quality Audit</span></div>
        <div class="code-block">${escapeHtml(audit.audit)}</div>
      </div>
    </div>

    <div style="margin-top:24px">
      <div class="card">
        <div class="card-header"><span class="card-title">UMAP 2D Projection (Static)</span></div>
        <img class="plot-image" src="${api.plotUrl('personas_umap.png')}" alt="UMAP 2D" />
      </div>
    </div>

    <div style="margin-top:24px">
      <div class="card">
        <div class="card-header"><span class="card-title">Interactive Feature Grid (SPLOM)</span><span class="badge badge-primary">Plotly</span></div>
        <div class="iframe-container">
          <iframe src="${api.interactiveUrl('interactive_feature_grid.html')}" title="Feature SPLOM"></iframe>
        </div>
      </div>
    </div>
  `;
}

function escapeHtml(s: string): string {
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
