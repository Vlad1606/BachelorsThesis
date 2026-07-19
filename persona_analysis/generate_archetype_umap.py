"""
Generate an annotated UMAP scatter plot highlighting the non-noise
behavioral archetypes with labeled callouts for the thesis presentation.

Reads: output/personas/trader_personas.csv
Writes: output/plots/archetype_detail.png  (overwrites radar version)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.offsetbox import AnchoredText
import matplotlib.patheffects as pe

# ── Config ──────────────────────────────────────────────────────────────
OUTPUT_DIR = "output"
INPUT_CSV = os.path.join(OUTPUT_DIR, "personas", "trader_personas.csv")
OUTPUT_PNG = os.path.join(OUTPUT_DIR, "plots", "archetype_detail.png")

# Archetype labels with key Z-score insight
PERSONA_LABELS = {
    0: ("P0: Passive Core",           "Low MFE (Z=−0.60)"),
    1: ("P1: Hyper-Disposition",      "Disposition Coef Z=+2.60"),
    2: ("P2: Regret-Averse",          "Regret₃₀ Z=+1.19 · Entry Z=+0.70"),
    3: ("P3: Reversal-Heavy",         "Disp. Coef Z=+0.51 · MAE Z=−0.68"),
    5: ("P5: Exit-Panic",             "Entry Quality Z=−0.99"),
    6: ("P6: High-Frequency",         "Holding Time Z=−0.37"),
    7: ("P7: High-Excursion",         "MFE Z=+0.66 · MAE Z=+0.68"),
}

# Colors – same palette as grid search for visual consistency
PERSONA_COLORS = {
    0: '#1f77b4',   # blue
    1: '#e6550d',   # burnt orange
    2: '#ff7f0e',   # orange
    3: '#2ca02c',   # green
    4: '#78b87e',   # muted green (large baseline)
    5: '#e377c2',   # pink
    6: '#9467bd',   # purple
    7: '#17becf',   # cyan
}


def main():
    print(f"Loading {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV)
    print(f"Loaded {len(df)} rows")

    # ── Figure Setup ────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(13, 9))
    fig.patch.set_facecolor('#fafafa')
    ax.set_facecolor('#f5f5f5')

    # ── 1. Plot noise as background ────────────────────────────────────
    noise = df[df['cluster'] == -1]
    ax.scatter(
        noise['umap_x'], noise['umap_y'],
        c='#e0e0e0', s=8, alpha=0.25, zorder=1,
        label=f'Noise (n={len(noise)}, {len(noise)/len(df)*100:.0f}%)'
    )

    # ── 2. Plot Persona 4 (large baseline) subtly ──────────────────────
    p4 = df[df['cluster'] == 4]
    ax.scatter(
        p4['umap_x'], p4['umap_y'],
        c=PERSONA_COLORS[4], s=18, alpha=0.35, zorder=2, edgecolors='none',
        label=f'P4: Baseline Active (n={len(p4)})'
    )

    # ── 3. Plot extreme archetypes prominently ─────────────────────────
    centroids = {}
    for cluster_id in sorted(PERSONA_LABELS.keys()):
        cluster_df = df[df['cluster'] == cluster_id]
        if cluster_df.empty:
            continue

        color = PERSONA_COLORS.get(cluster_id, '#333333')
        name, _ = PERSONA_LABELS[cluster_id]

        ax.scatter(
            cluster_df['umap_x'], cluster_df['umap_y'],
            c=color, s=35, alpha=0.85, zorder=3,
            edgecolors='white', linewidths=0.4,
            label=f'{name} (n={len(cluster_df)})'
        )

        # Compute centroid for annotation placement
        cx = cluster_df['umap_x'].mean()
        cy = cluster_df['umap_y'].mean()
        centroids[cluster_id] = (cx, cy)

    # ── 4. Add archetype annotations ───────────────────────────────────
    # Manual offsets to avoid overlap — tuned to the UMAP layout
    # Format: cluster_id -> (dx, dy) offset in data coords
    offsets = {
        0: (-2.5, 1.2),
        1: (-2.0, 1.8),
        2: (2.0, 0.2),    # Lowered from 1.3 to avoid subtitle overlap
        3: (2.5, -0.5),   # Moved from -3.5 to 2.5 to shift to the right
        5: (2.5, -0.5),
        6: (2.0, -1.8),   # Shifted down from -1.0 to avoid overlap
        7: (1.5, 1.2),
    }

    for cluster_id, (cx, cy) in centroids.items():
        name, detail = PERSONA_LABELS[cluster_id]
        color = PERSONA_COLORS.get(cluster_id, '#333333')
        dx, dy = offsets.get(cluster_id, (1.5, 1.0))

        annotation_text = f"{name}\n{detail}"

        ax.annotate(
            annotation_text,
            xy=(cx, cy),
            xytext=(cx + dx, cy + dy),
            fontsize=8,
            fontweight='bold',
            color='#222222',
            ha='center',
            va='center',
            bbox=dict(
                boxstyle='round,pad=0.4',
                facecolor='white',
                edgecolor=color,
                linewidth=1.8,
                alpha=0.92
            ),
            arrowprops=dict(
                arrowstyle='-|>',
                color=color,
                lw=1.5,
                connectionstyle='arc3,rad=0.15'
            ),
            zorder=10
        )

    # ── 5. Styling ──────────────────────────────────────────────────────
    ax.set_xlabel('UMAP Dimension 1', fontsize=11, color='#444444', labelpad=8)
    ax.set_ylabel('UMAP Dimension 2', fontsize=11, color='#444444', labelpad=8)
    ax.set_title(
        'Isolated Cognitive Core Clusters',
        fontsize=16, fontweight='bold', color='#222222', pad=30
    )

    # Subtitle
    ax.text(
        0.5, 1.015,
        'HDBSCAN (leaf, mcs=25, ms=3) on 8 Behavioral Bias Dimensions  ·  N=2,005 Traders',
        transform=ax.transAxes, fontsize=9, color='#888888',
        ha='center', va='bottom'
    )

    ax.grid(True, linestyle='--', alpha=0.2, color='#cccccc')
    ax.tick_params(colors='#888888', labelsize=9)
    for spine in ax.spines.values():
        spine.set_color('#dddddd')

    # Legend — compact, bottom-left
    legend = ax.legend(
        loc='lower left',
        fontsize=8,
        frameon=True,
        facecolor='white',
        edgecolor='#cccccc',
        framealpha=0.92,
        ncol=2,
        columnspacing=1.2,
        handlelength=1.5,
        markerscale=1.2,
    )
    legend.get_frame().set_linewidth(0.6)

    plt.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=200, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved annotated UMAP to: {OUTPUT_PNG}")


if __name__ == '__main__':
    main()
