

export interface StatsResponse {
  total_traders: number;
  cluster_count: number;
  noise_count: number;
  noise_pct: number;
  top_feature: string | null;
  cluster_distribution: Record<string, number>;
}

export interface Trader {
  trader_id: number;
  room_id: number;
  user_id: number;
  pnl: number | null;
  pnl_percentage: number | null;
  return_on_volume: number | null;
  total_volume: number | null;
  client_deals_count: number | null;
  incoming_calls_count: number | null;
  answered_calls_count: number | null;
  position_abs_avg: number | null;
  position_reversal: number | null;
  broken_position_count: number | null;
  news_reaction: number | null;
  news_vote_accuracy: number | null;
  disposition_coef: number | null;
  holding_asymmetry: number | null;
  entry_quality: number | null;
  username: string | null;
  cluster: number;
  umap_x: number | null;
  umap_y: number | null;
  [key: string]: unknown;
}

export interface ClusterProfile {
  cluster: number;
  pnl_percentage: number;
  client_deals_count: number;
  incoming_calls_count: number;
  answered_calls_count: number;
  position_abs_avg: number;
  position_reversal: number;
  broken_position_count: number;
  news_reaction: number;
  news_vote_accuracy: number;
  disposition_coef: number;
  holding_asymmetry: number;
  entry_quality: number;
  [key: string]: number;
}

export interface FeatureImportance {
  Feature: string;
  Importance: number;
}

export interface ReportResponse {
  markdown: string;
  html: string;
}

export interface RulesResponse {
  rules: string;
}

export interface AuditResponse {
  audit: string;
}

export interface TraderResponse {
  trader: Trader;
  cluster_average: ClusterProfile | null;
}

export interface PipelineConfig {
  level?: 'trader' | 'user';
  room_ids?: string;
  clustering_algo?: 'hdbscan' | 'kmeans';
  k_min?: number;
  k_max?: number;
}

export interface PipelineStatusResponse {
  status: 'idle' | 'running' | 'completed' | 'error';
  started_at: number | null;
  finished_at: number | null;
  log: string;
  error: string | null;
  config: PipelineConfig | null;
  elapsed_seconds?: number;
}

export interface ReloadResponse {
  reloaded: boolean;
  traders_loaded: number;
  data_level: string | null;
}
