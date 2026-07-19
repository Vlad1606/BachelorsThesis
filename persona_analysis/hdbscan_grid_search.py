import os
import sys
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hdbscan
import umap
from sklearn.preprocessing import QuantileTransformer

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import fetch_data
from bias_data_loader import BiasDataLoader
from bias_metrics import calculate_bias_metrics

def main():
    warnings.filterwarnings('ignore')
    
    output_dir = "output_hdbscan"
    plots_dir = os.path.join(output_dir, "grid_search_plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    print("Loading database trader sessions...")
    raw_df = fetch_data()
    if raw_df is None or raw_df.empty:
        print("Error: No data loaded.")
        return
        
    print(f"Loaded {len(raw_df)} active trader sessions.")
    print("Filtering out passive traders with fewer than 10 deals...")
    raw_df = raw_df[raw_df['client_deals_count'] >= 10].copy()
    print(f"Retained {len(raw_df)} trader sessions.")
    
    # =========================================
    # 2. CALCULATE BIAS METRICS
    # =========================================
    print("Calculating and merging psychological bias metrics...")
    room_ids = raw_df['room_id'].unique().tolist()
    loader = BiasDataLoader(room_ids)
    loader.load_data()
    outcomes, unrealized = loader.reconstruct_outcomes()
    bias_df, _ = calculate_bias_metrics(outcomes, unrealized)
    
    cols_to_use = [
        'room_id', 'trader_id', 
        'disposition_coef', 'holding_asymmetry', 
        'entry_quality', 'regret_30s', 'regret_60s', 
        'holding_time_vol_adj', 'mfe', 'mae'
    ]
    bias_subset = bias_df[cols_to_use]
    df = raw_df.merge(bias_subset, on=['room_id', 'trader_id'], how='left')
    
    # =========================================
    # 3. FEATURE CLEANING & ENGINEERING
    # =========================================
    bias_features = [
        'disposition_coef', 
        'holding_asymmetry', 
        'entry_quality',
        'regret_30s',
        'regret_60s',
        'holding_time_vol_adj',
        'mfe',
        'mae'
    ]
    operational_features = [
        'pnl_percentage', 
        'client_deals_count',
        'position_abs_avg', 
        'position_reversal',
        'broken_position_count'
    ]
    feature_cols = bias_features + operational_features
    
    df['holding_asymmetry'] = df['holding_asymmetry'].fillna(1.0)
    for c in feature_cols:
        if c not in df.columns:
            df[c] = 0.0
    df[feature_cols] = df[feature_cols].fillna(0.0)
    
    # Convert all to float
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)
        
    # =========================================
    # 4. TRANSFORMS & SCALING
    # =========================================
    def symmetric_log(x):
        return np.sign(x) * np.log1p(np.abs(x))
        
    def transform_features(data, skew_cols, pnl_cols):
        data_transformed = data.copy()
        for c in skew_cols:
            if c in data_transformed.columns:
                data_transformed[c] = np.log1p(np.abs(data_transformed[c]))
        for c in pnl_cols:
            if c in data_transformed.columns:
                data_transformed[c] = symmetric_log(data_transformed[c])
        return data_transformed
        
    agg_skew_cols = ['broken_position_count', 'client_deals_count', 'position_abs_avg']
    agg_pnl_cols = ['pnl_percentage', 'lifetime_pnl']
    analysis_df = transform_features(df, agg_skew_cols, agg_pnl_cols)
    
    # Handle infinite values
    if np.isinf(analysis_df[feature_cols]).any().any():
        analysis_df[feature_cols] = analysis_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
        
    # Auto-pruning
    clustering_features = bias_features.copy()
    corr_matrix = analysis_df[clustering_features].corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > 0.85)]
    print(f"Auto-Pruned Features: {to_drop}")
    clustering_features = [f for f in clustering_features if f not in to_drop]
    
    # Quantile Transform to Normal distribution
    scaler = QuantileTransformer(output_distribution='normal', random_state=42, n_quantiles=min(len(analysis_df), 1000))
    X_scaled = scaler.fit_transform(analysis_df[clustering_features])
    
    # =========================================
    # 5. UMAP EMBEDDING (COMPUTED ONCE FOR CONSISTENCY)
    # =========================================
    print("Computing 2D UMAP projection once for perfect visual comparability...")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42, n_jobs=-1)
    umap_embedding = reducer.fit_transform(X_scaled)
    
    # =========================================
    # 6. GRID SEARCH SWEEP
    # =========================================
    min_cluster_sizes = [15, 20, 25, 30, 40]
    min_samples_options = [2, 3, 5, 10]
    selection_methods = ['eom', 'leaf']
    
    grid_search_metrics = []
    
    total_runs = len(min_cluster_sizes) * len(min_samples_options) * len(selection_methods)
    print(f"Starting Grid Search Sweep of {total_runs} combinations...")
    
    run_count = 0
    for mcs in min_cluster_sizes:
        for ms in min_samples_options:
            for method in selection_methods:
                run_count += 1
                sys.stdout.write(f"\rRunning {run_count}/{total_runs} (mcs={mcs}, ms={ms}, method={method})...")
                sys.stdout.flush()
                
                # Fit HDBSCAN
                clusterer = hdbscan.HDBSCAN(
                    min_cluster_size=mcs,
                    min_samples=ms,
                    cluster_selection_method=method,
                    gen_min_span_tree=True
                )
                labels = clusterer.fit_predict(X_scaled)
                
                # Compute Metrics
                n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                noise_count = (labels == -1).sum()
                noise_pct = (noise_count / len(labels)) * 100
                
                # Record metrics
                grid_search_metrics.append({
                    'min_cluster_size': mcs,
                    'min_samples': ms,
                    'selection_method': method,
                    'n_clusters': n_clusters,
                    'noise_percentage': round(noise_pct, 2)
                })
                
                # Plotting
                plt.figure(figsize=(10, 8), dpi=120)
                plt.gca().set_facecolor('#fdfdfd')
                
                # Plot noise
                noise_mask = (labels == -1)
                plt.scatter(
                    umap_embedding[noise_mask, 0],
                    umap_embedding[noise_mask, 1],
                    c='#e0e0e0',
                    s=10,
                    alpha=0.3,
                    label='Noise (Cluster -1)'
                )
                
                # Plot active clusters
                unique_labels = sorted(list(set(labels)))
                if -1 in unique_labels:
                    unique_labels.remove(-1)
                    
                colors = plt.cm.get_cmap('tab20', max(20, len(unique_labels)))
                for idx, cluster_id in enumerate(unique_labels):
                    cluster_mask = (labels == cluster_id)
                    cluster_size = cluster_mask.sum()
                    plt.scatter(
                        umap_embedding[cluster_mask, 0],
                        umap_embedding[cluster_mask, 1],
                        color=colors(idx),
                        s=25,
                        alpha=0.85,
                        edgecolors='none',
                        label=f"Persona {cluster_id} (n={cluster_size})"
                    )
                
                plt.title(
                    f"HDBSCAN: method={method}, min_cluster_size={mcs}, min_samples={ms}\n"
                    f"Found {n_clusters} Clusters | {noise_pct:.1f}% Noise (n={noise_count})",
                    fontsize=12, fontweight='bold', pad=12
                )
                plt.xlabel("UMAP Coordinate 1", fontsize=10)
                plt.ylabel("UMAP Coordinate 2", fontsize=10)
                plt.grid(True, linestyle='--', alpha=0.3, color='#cccccc')
                
                # Legend placement
                plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left", borderaxespad=0, frameon=True, facecolor='#fafafa')
                plt.tight_layout()
                
                # Save plot
                plot_filename = f"umap_{method}_mcs{mcs}_ms{ms}.png"
                plt.savefig(os.path.join(plots_dir, plot_filename), bbox_inches='tight')
                plt.close()
                
    print("\nSweep Complete! Generating metrics files...")
    
    # Save CSV
    metrics_df = pd.DataFrame(grid_search_metrics)
    csv_path = os.path.join(output_dir, "grid_search_metrics.csv")
    metrics_df.to_csv(csv_path, index=False)
    print(f"Saved metrics CSV to: {csv_path}")
    print(f"Saved all 2D UMAP plots to: {plots_dir}/")
    print("=========================================")

if __name__ == "__main__":
    main()
