"""
Generate a side-by-side UMAP manifold comparison:
1. All-Features Space (Negative Control) - including operational metrics.
2. Bias-Only Space (Optimal Isolation) - using only the 8 psychological biases.

Reads: output/personas/trader_personas.csv
Writes: output/plots/negative_control_umap.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hdbscan
import umap
from sklearn.preprocessing import QuantileTransformer

# ── Config ──────────────────────────────────────────────────────────────
OUTPUT_DIR = "output"
INPUT_CSV  = os.path.join(OUTPUT_DIR, "personas", "trader_personas.csv")
OUTPUT_PNG = os.path.join(OUTPUT_DIR, "plots", "negative_control_umap.png")

BIAS_FEATURES = [
    'disposition_coef', 'holding_asymmetry', 'entry_quality',
    'regret_30s', 'regret_60s', 'holding_time_vol_adj', 'mfe', 'mae'
]

OPERATIONAL_FEATURES = [
    'pnl_percentage', 'client_deals_count', 'position_abs_avg',
    'position_reversal', 'broken_position_count'
]

# Style and colors
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
})

# Predefined colors for Bias-Only (matching archetype_detail.png)
BIAS_COLORS = {
    -1: '#e0e0e0',  # Noise (grey)
    0: '#1f77b4',   # blue
    1: '#e6550d',   # burnt orange
    2: '#ff7f0e',   # orange
    3: '#2ca02c',   # green
    4: '#78b87e',   # muted green (baseline)
    5: '#e377c2',   # pink
    6: '#9467bd',   # purple
    7: '#17becf',   # cyan
}

def main():
    print(f"Loading {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV)
    print(f"Loaded {len(df)} traders.")

    # 1. PREPARE BIAS-ONLY SPACE (Use precomputed UMAP and clusters for exact alignment)
    print("Preparing Bias-Only space data...")
    bias_x = df['umap_x'].values
    bias_y = df['umap_y'].values
    bias_clusters = df['cluster'].values
    n_bias_clusters = len(set(bias_clusters)) - (1 if -1 in bias_clusters else 0)
    print(f"  -> Bias-Only has {n_bias_clusters} clusters + noise.")

    # 2. COMPUTE ALL-FEATURES SPACE (Negative Control)
    print("Computing All-Features space...")
    all_features = BIAS_FEATURES + OPERATIONAL_FEATURES
    
    # Fill NAs
    df['holding_asymmetry'] = df['holding_asymmetry'].fillna(1.0)
    for c in all_features:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0.0)
        
    df_transformed = df.copy()
    
    # Apply log-transforms for skewed features
    agg_skew_cols = ['broken_position_count', 'client_deals_count', 'position_abs_avg']
    for c in agg_skew_cols:
        df_transformed[c] = np.log1p(np.abs(df_transformed[c]))
        
    df_transformed['pnl_percentage'] = np.sign(df_transformed['pnl_percentage']) * np.log1p(np.abs(df_transformed['pnl_percentage']))

    # Scale
    scaler = QuantileTransformer(output_distribution='normal', random_state=42, n_quantiles=min(len(df), 1000))
    X_scaled = scaler.fit_transform(df_transformed[all_features])

    # Run HDBSCAN
    print("Running HDBSCAN on All-Features space...")
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=25,
        min_samples=3,
        cluster_selection_method='leaf',
        gen_min_span_tree=True
    )
    all_clusters = clusterer.fit_predict(X_scaled)
    n_all_clusters = len(set(all_clusters)) - (1 if -1 in all_clusters else 0)
    print(f"  -> All-Features space has {n_all_clusters} clusters + noise.")

    # Run UMAP
    print("Running UMAP on All-Features space...")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42, n_jobs=-1)
    embedding = reducer.fit_transform(X_scaled)
    all_x = embedding[:, 0]
    all_y = embedding[:, 1]

    # Generate a distinct colormap for the All-Features micro-clusters
    unique_all_clusters = sorted(list(set(all_clusters)))
    colormap = plt.cm.get_cmap('tab20', len(unique_all_clusters))
    all_colors = {c: colormap(i) if c != -1 else '#e0e0e0' for i, c in enumerate(unique_all_clusters)}

    # ── PLOT ────────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    fig.patch.set_facecolor('#fafafa')

    # Panel 1: All-Features Space (Negative Control)
    ax1.set_facecolor('#f5f5f5')
    # Plot noise
    noise_mask = all_clusters == -1
    ax1.scatter(
        all_x[noise_mask], all_y[noise_mask],
        c='#d3d3d3', s=10, alpha=0.25, zorder=1, label='Noise / Unclassified'
    )
    # Plot clusters
    for c in unique_all_clusters:
        if c == -1:
            continue
        mask = all_clusters == c
        ax1.scatter(
            all_x[mask], all_y[mask],
            c=[all_colors[c]], s=20, alpha=0.8, zorder=2,
            edgecolors='none', label=f'Cluster {c} (n={mask.sum()})'
        )

    ax1.set_title('All-Features Space (Negative Control)\nBiases + Operational scale (Volume, P&L, Deals count)',
                 fontsize=15, fontweight='bold', pad=15, color='#333333')
    ax1.set_xlabel('UMAP Dimension 1', labelpad=8)
    ax1.set_ylabel('UMAP Dimension 2', labelpad=8)
    ax1.grid(True, linestyle='--', alpha=0.2, color='#cccccc')
    for spine in ax1.spines.values():
        spine.set_color('#dddddd')
    # Add annotation for fracturing
    ax1.text(0.05, 0.05, f'Fractured into {n_all_clusters} micro-clusters\nDriven by operational metrics scale',
             transform=ax1.transAxes, fontsize=11, color='#aa3333', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='#dddddd', alpha=0.9))

    # Panel 2: Bias-Only Space (Optimal Isolation)
    ax2.set_facecolor('#f5f5f5')
    # Plot noise
    noise_mask = bias_clusters == -1
    ax2.scatter(
        bias_x[noise_mask], bias_y[noise_mask],
        c='#d3d3d3', s=10, alpha=0.25, zorder=1, label='Noise / Unclassified'
    )
    # Plot clusters
    unique_bias_clusters = sorted(list(set(bias_clusters)))
    for c in unique_bias_clusters:
        if c == -1:
            continue
        mask = bias_clusters == c
        color = BIAS_COLORS.get(c, '#555555')
        # Label mapping
        label_text = f'P{c}'
        if c == 4:
            label_text += ' (Baseline)'
        ax2.scatter(
            bias_x[mask], bias_y[mask],
            c=color, s=20, alpha=0.8, zorder=2,
            edgecolors='none', label=f'{label_text} (n={mask.sum()})'
        )

    ax2.set_title('Bias-Only Space (Optimal Isolation)\nPure psychological cognitive bias dimensions',
                 fontsize=15, fontweight='bold', pad=15, color='#333333')
    ax2.set_xlabel('UMAP Dimension 1', labelpad=8)
    ax2.set_ylabel('UMAP Dimension 2', labelpad=8)
    ax2.grid(True, linestyle='--', alpha=0.2, color='#cccccc')
    for spine in ax2.spines.values():
        spine.set_color('#dddddd')
    # Add annotation for clarity
    ax2.text(0.05, 0.05, f'Distilled into {n_bias_clusters} clean behavioral cores\nOperational scale neutralized',
             transform=ax2.transAxes, fontsize=11, color='#33aa33', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='#dddddd', alpha=0.9))

    # Main Title
    plt.suptitle('Topological Proof: Bias-Only vs. All-Features Manifold',
                 fontsize=18, fontweight='bold', color='#111111', y=0.99)

    plt.tight_layout()
    # Adjust spacing for title
    plt.subplots_adjust(top=0.84)
    
    # Save
    fig.savefig(OUTPUT_PNG, dpi=200, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved manifold comparison to: {OUTPUT_PNG}")

if __name__ == '__main__':
    main()
