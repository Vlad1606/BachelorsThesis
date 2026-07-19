"""
Generate a beautiful 3D UMAP scatter plot of the trader personas,
highlighting the cognitive core clusters in 3D space.

Reads: output/personas/trader_personas.csv
Writes: output/plots/umap_3d_manifold.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import umap
from sklearn.preprocessing import QuantileTransformer

# ── Config ──────────────────────────────────────────────────────────────
OUTPUT_DIR = "output"
INPUT_CSV  = os.path.join(OUTPUT_DIR, "personas", "trader_personas.csv")
OUTPUT_PNG = os.path.join(OUTPUT_DIR, "plots", "umap_3d_manifold.png")

BIAS_FEATURES = [
    'disposition_coef', 'holding_asymmetry', 'entry_quality',
    'regret_30s', 'regret_60s', 'holding_time_vol_adj', 'mfe', 'mae'
]

# Colors – same palette as archetype_detail.png for visual consistency
PERSONA_COLORS = {
    -1: '#e0e0e0',  # grey
    0: '#1f77b4',   # blue
    1: '#e6550d',   # burnt orange
    2: '#ff7f0e',   # orange
    3: '#2ca02c',   # green
    4: '#78b87e',   # muted green (large baseline)
    5: '#e377c2',   # pink
    6: '#9467bd',   # purple
    7: '#17becf',   # cyan
}

PERSONA_LABELS = {
    -1: 'Noise / Unclassified',
    0: 'P0: Passive Core',
    1: 'P1: Hyper-Disposition',
    2: 'P2: Regret-Averse',
    3: 'P3: Reversal-Heavy',
    4: 'P4: Baseline Active',
    5: 'P5: Exit-Panic',
    6: 'P6: High-Frequency',
    7: 'P7: High-Excursion',
}

def main():
    print(f"Loading {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV)
    print(f"Loaded {len(df)} traders.")

    # 1. SCALE DATA
    print("Scaling features...")
    df['holding_asymmetry'] = df['holding_asymmetry'].fillna(1.0)
    for c in BIAS_FEATURES:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0.0)

    scaler = QuantileTransformer(output_distribution='normal', random_state=42, n_quantiles=min(len(df), 1000))
    X_scaled = scaler.fit_transform(df[BIAS_FEATURES])

    # 2. RUN 3D UMAP
    print("Running 3D UMAP projection (n_components=3, n_jobs=-1)...")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=3, random_state=42, n_jobs=-1)
    embedding = reducer.fit_transform(X_scaled)
    
    df['umap_3d_x'] = embedding[:, 0]
    df['umap_3d_y'] = embedding[:, 1]
    df['umap_3d_z'] = embedding[:, 2]

    # 3. PLOT
    print("Generating 3D plot...")
    fig = plt.figure(figsize=(14, 11))
    fig.patch.set_facecolor('#fafafa')
    
    ax = fig.add_subplot(111, projection='3d')
    ax.set_facecolor('#fafafa')

    # Plot Noise (underneath)
    noise = df[df['cluster'] == -1]
    ax.scatter(
        noise['umap_3d_x'], noise['umap_3d_y'], noise['umap_3d_z'],
        c=PERSONA_COLORS[-1], s=12, alpha=0.18, zorder=1,
        label=f'Noise (n={len(noise)})'
    )

    # Plot Baseline Active (semi-prominently)
    p4 = df[df['cluster'] == 4]
    ax.scatter(
        p4['umap_3d_x'], p4['umap_3d_y'], p4['umap_3d_z'],
        c=PERSONA_COLORS[4], s=25, alpha=0.35, zorder=2, edgecolors='none',
        label=f'P4: Baseline Active (n={len(p4)})'
    )

    # Plot Extreme Archetypes
    for cluster_id in sorted(PERSONA_COLORS.keys()):
        if cluster_id in [-1, 4]:
            continue
        cluster_df = df[df['cluster'] == cluster_id]
        if cluster_df.empty:
            continue
            
        color = PERSONA_COLORS[cluster_id]
        label = f"{PERSONA_LABELS[cluster_id]} (n={len(cluster_df)})"
        
        ax.scatter(
            cluster_df['umap_3d_x'], cluster_df['umap_3d_y'], cluster_df['umap_3d_z'],
            c=color, s=55, alpha=0.85, zorder=3, edgecolors='white', linewidths=0.5,
            label=label
        )

    # Set views for optimal separation of cognitive attractors
    ax.view_init(elev=20, azim=45)

    # Labels and titles
    ax.set_xlabel('UMAP Dim 1', labelpad=10, fontsize=11, fontweight='bold', color='#444444')
    ax.set_ylabel('UMAP Dim 2', labelpad=10, fontsize=11, fontweight='bold', color='#444444')
    ax.set_zlabel('UMAP Dim 3', labelpad=10, fontsize=11, fontweight='bold', color='#444444')

    # Title and Subtitle positioned via figure level text to avoid overlap with 3D projection
    plt.suptitle(
        'Three-Dimensional Behavioral Manifold',
        fontsize=18, fontweight='bold', color='#111111', y=0.96
    )
    
    # Subtitle
    fig.text(
        0.5, 0.92,
        'UMAP 3D Projection of Isolated Cognitive Cores (HDBSCAN leaf, mcs=25, ms=3) · N=2,005 Traders',
        fontsize=11, color='#666666', ha='center'
    )

    # Remove axis backgrounds for cleaner look
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('#e0e0e0')
    ax.yaxis.pane.set_edgecolor('#e0e0e0')
    ax.zaxis.pane.set_edgecolor('#e0e0e0')
    
    ax.grid(True, linestyle='--', alpha=0.15, color='#cccccc')

    # Legend
    legend = ax.legend(
        loc='upper right',
        bbox_to_anchor=(0.95, 0.85),
        fontsize=10,
        frameon=True,
        facecolor='white',
        edgecolor='#cccccc',
        framealpha=0.92,
    )
    legend.get_frame().set_linewidth(0.6)

    # Remove tight_layout as it clips 3D labels, use explicit subplots_adjust
    plt.subplots_adjust(left=0.1, right=0.85, bottom=0.05, top=0.86)
    
    # Save to both output/plots and images/
    fig.savefig(OUTPUT_PNG, dpi=200, facecolor=fig.get_facecolor())
    
    # Ensure images/ directory exists and copy it there too
    os.makedirs(os.path.join("images"), exist_ok=True)
    images_path = os.path.join("images", "umap_3d_manifold.png")
    fig.savefig(images_path, dpi=200, facecolor=fig.get_facecolor())
    
    plt.close()
    print(f"Saved 3D manifold UMAP to: {OUTPUT_PNG} and {images_path}")

if __name__ == '__main__':
    main()
