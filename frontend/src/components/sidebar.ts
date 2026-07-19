

import { currentPath, navigate } from '../router';

interface NavItem {
  icon: string;
  label: string;
  path: string;
}

const NAV_ITEMS: { section: string; items: NavItem[] }[] = [
  {
    section: 'Overview',
    items: [
      { icon: '—', label: 'Dashboard', path: '/' },
    ],
  },
  {
    section: 'Analysis',
    items: [
      { icon: '—', label: 'Cluster Explorer', path: '/clusters' },
      { icon: '—', label: 'Bias Analysis', path: '/bias' },
      { icon: '—', label: 'Explainability', path: '/explainability' },
    ],
  },
  {
    section: 'Data',
    items: [
      { icon: '—', label: 'Trader Lookup', path: '/trader' },
      { icon: '—', label: 'Raw Data', path: '/data' },
    ],
  },
  {
    section: 'System',
    items: [
      { icon: '—', label: 'Run Pipeline', path: '/pipeline' },
    ],
  },
];

export function renderSidebar(container: HTMLElement): void {
  container.innerHTML = `
    <div class="sidebar-brand">
      <h1>Persona Analysis</h1>
      <div class="subtitle">Dashboard</div>
    </div>
    <nav class="sidebar-nav">
      ${NAV_ITEMS.map(section => `
        <div class="nav-section-label">${section.section}</div>
        ${section.items.map(item => `
          <a class="nav-item${currentPath() === item.path ? ' active' : ''}"
             data-path="${item.path}" href="#${item.path}">
            <span class="nav-icon">${item.icon}</span>
            <span>${item.label}</span>
          </a>
        `).join('')}
      `).join('')}
    </nav>
  `;

  // Click handlers
  container.querySelectorAll<HTMLAnchorElement>('.nav-item').forEach(el => {
    el.addEventListener('click', (e) => {
      e.preventDefault();
      const path = el.dataset.path!;
      navigate(path);
    });
  });
}

// Update active state without full re-render
export function updateSidebarActive(): void {
  const path = currentPath();
  document.querySelectorAll('.nav-item').forEach(el => {
    const itemPath = (el as HTMLElement).dataset.path;
    el.classList.toggle('active', itemPath === path);
  });
}
