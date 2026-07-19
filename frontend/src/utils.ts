

export const CLUSTER_COLORS: string[] = [
  '#818cf8',
  '#34d399',
  '#fbbf24',
  '#f87171', 
  '#38bdf8', 
  '#a78bfa', 
  '#fb923c', 
  '#2dd4bf', 
  '#e879f9', 
  '#84cc16', 
  '#f472b6', 
  '#22d3ee', 
  '#facc15', 
  '#4ade80', 
  '#c084fc', 
  '#fb7185', 
  '#60a5fa', 
  '#a3e635', 
  '#f97316', 
  '#67e8f9', 
];

export function clusterColor(id: number): string {
  if (id < 0) return '#475569'; 
  return CLUSTER_COLORS[id % CLUSTER_COLORS.length];
}

export function fmt(n: number | null | undefined, decimals = 0): string {
  if (n == null || isNaN(n)) return '—';
  return n.toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

export function featureName(raw: string | number): string {
  return String(raw)
    .replace(/_/g, ' ')
    .replace(/\b\w/g, c => c.toUpperCase());
}


export function debounce<T extends (...args: any[]) => any>(
  fn: T,
  ms: number
): (...args: Parameters<T>) => void {
  let timer: ReturnType<typeof setTimeout>;
  return (...args: Parameters<T>) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), ms);
  };
}
