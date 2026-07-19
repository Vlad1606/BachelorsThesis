import './style.css';
import { registerRoute, startRouter } from './router';
import { renderSidebar, updateSidebarActive } from './components/sidebar';
import { renderDashboard } from './pages/dashboard';
import { renderClusters } from './pages/clusters';
import { renderBias } from './pages/bias';
import { renderExplainability } from './pages/explainability';
import { renderTrader } from './pages/trader';
import { renderData } from './pages/data';
import { renderPipeline } from './pages/pipeline';

// Mount sidebar
const sidebar = document.getElementById('sidebar')!;
renderSidebar(sidebar);

// Content container
const content = document.getElementById('content')!;

function pageHandler(renderFn: (el: HTMLElement, params?: Record<string, string>) => Promise<void>) {
  return async (params?: Record<string, string>) => {
    updateSidebarActive();
    content.innerHTML = `
      <div class="loading-screen">
        <div class="loading-spinner"></div>
        <p>Loading…</p>
      </div>
    `;
    try {
      await renderFn(content, params);
    } catch (err) {
      console.error('Page render error:', err);
      content.innerHTML = `
        <div class="card" style="margin-top:40px;">
          <div class="empty-state">
            <div class="empty-icon">!</div>
            <p>Failed to load page. Make sure the API server is running on <code>localhost:5005</code>.</p>
            <p style="margin-top:8px;font-family:var(--font-mono);font-size:11px;color:var(--danger);">${err}</p>
          </div>
        </div>
      `;
    }
  };
}

// Register routes
registerRoute('/', pageHandler(renderDashboard));
registerRoute('/clusters', pageHandler(renderClusters));
registerRoute('/bias', pageHandler(renderBias));
registerRoute('/explainability', pageHandler(renderExplainability));
registerRoute('/trader', pageHandler(renderTrader));
registerRoute('/trader/:id', pageHandler(renderTrader));
registerRoute('/data', pageHandler(renderData));
registerRoute('/pipeline', pageHandler(renderPipeline));

// Start routing
startRouter();


window.addEventListener('hashchange', () => {
  renderSidebar(sidebar);
});

// Lightbox for plot images
const lightbox = document.getElementById('lightbox')!;
const lightboxImg = document.getElementById('lightbox-img') as HTMLImageElement;

document.addEventListener('click', (e) => {
  const target = e.target as HTMLElement;
  if (target.classList.contains('plot-image') && target.tagName === 'IMG') {
    lightboxImg.src = (target as HTMLImageElement).src;
    lightbox.style.display = 'flex';
  }
});

lightbox.addEventListener('click', () => {
  lightbox.style.display = 'none';
  lightboxImg.src = '';
});

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && lightbox.style.display === 'flex') {
    lightbox.style.display = 'none';
    lightboxImg.src = '';
  }
});
