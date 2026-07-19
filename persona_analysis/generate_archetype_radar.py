"""
Generate a publication-quality radar chart showing the Z-score behavioral
fingerprint of each non-noise persona discovered by HDBSCAN clustering.

Reads: output/personas/trader_personas.csv
Writes: output/plots/archetype_detail.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.patheffects as pe

# ── Config ──────────────────────────────────────────────────────────────
OUTPUT_DIR = "output"
INPUT_CSV = os.path.join(OUTPUT_DIR, "personas", "trader_personas.csv")
OUTPUT_PNG = os.path.join(OUTPUT_DIR, "plots", "archetype_detail.png")

# Bias features used in clustering (the "cognitive dimensions")
BIAS_FEATURES = [
    'disposition_coef',
    'holding_asymmetry',
    'entry_quality',
    'regret_30s',
    'regret_60s',
    'holding_time_vol_adj',
    'mfe',
    'mae',
]

# Human-readable labels for the radar spokes
FEATURE_LABELS = {
    'disposition_coef':     'Disposition\nCoefficient',
    'holding_asymmetry':    'Holding\nAsymmetry',
    'entry_quality':        'Entry\nQuality',
    'regret_30s':           'Regret\n(30s)',
    'regret_60s':           'Regret\n(60s)',
    'holding_time_vol_adj': 'Holding Time\n(Vol-Adj)',
    'mfe':                  'MFE',
    'mae':                  'MAE',
}

# Archetype names from thesis
PERSONA_NAMES = {
    0: 'P0: Passive Core',
    1: 'P1: Hyper-Disposition',
    2: 'P2: Regret-Averse',
    3: 'P3: Reversal-Heavy',
    4: 'P4: Baseline Active',
    5: 'P5: Exit-Panic',
    6: 'P6: High-Frequency',
    7: 'P7: High-Excursion',
}

# Colors – distinct, colorblind-friendly palette
PERSONA_COLORS = {
    0: '#6baed6',   # steel blue
    1: '#e6550d',   # burnt orange
    2: '#fdae6b',   # peach
    3: '#74c476',   # green
    4: '#969696',   # grey (large baseline cluster)
    5: '#e377c2',   # pink
    6: '#9467bd',   # purple
    7: '#17becf',   # cyan
}


def compute_zscores(df, features):
    """Compute Z-scores of cluster means relative to global population."""
    global_mean = df[features].mean()
    global_std = df[features].std()
    # Avoid division by zero
    global_std = global_std.replace(0, 1)

    cluster_means = df.groupby('cluster')[features].mean()
    z_scores = (cluster_means - global_mean) / global_std
    return z_scores


def make_radar(z_scores, features, output_path):
    """Generate a multi-persona radar chart."""
    labels = [FEATURE_LABELS.get(f, f) for f in features]
    n_features = len(features)

    # Compute angles for each axis
    angles = np.linspace(0, 2 * np.pi, n_features, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    # ── Figure Setup ────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor('#fafafa')
    ax.set_facecolor('#fafafa')

    # Style the grid
    ax.spines['polar'].set_visible(False)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    # Draw custom grid circles
    grid_levels = [-2, -1, 0, 1, 2, 3]
    # Shift everything so the minimum grid level maps to 0 on the radial axis
    radial_offset = abs(min(grid_levels))

    ax.set_ylim(0, max(grid_levels) + radial_offset + 0.5)

    for level in grid_levels:
        circle = plt.Circle((0, 0), level + radial_offset, transform=ax.transData,
                             fill=False, color='#cccccc', linewidth=0.6,
                             linestyle='--' if level != 0 else '-')
        # Use manual grid labels instead
    ax.set_rticks([g + radial_offset for g in grid_levels])
    ax.set_yticklabels([f'{g:+.0f}σ' if g != 0 else '0' for g in grid_levels],
                       fontsize=8, color='#666666')
    ax.yaxis.grid(True, color='#dddddd', linewidth=0.5, linestyle='--')
    ax.xaxis.grid(True, color='#dddddd', linewidth=0.5)

    # Draw the zero-line prominently
    zero_circle_r = 0 + radial_offset
    theta_circle = np.linspace(0, 2 * np.pi, 200)
    ax.plot(theta_circle, [zero_circle_r] * 200, color='#999999',
            linewidth=1.2, linestyle='-', zorder=1)

    # Set spoke labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10, fontweight='bold', color='#333333')

    # ── Plot Each Persona ───────────────────────────────────────────────
    # Only plot non-noise clusters, skip Persona 4 (large baseline – clutters the chart)
    personas_to_plot = [c for c in sorted(z_scores.index) if c >= 0 and c != 4]

    for cluster_id in personas_to_plot:
        values = z_scores.loc[cluster_id, features].values.tolist()
        values_shifted = [v + radial_offset for v in values]
        values_shifted += values_shifted[:1]  # close polygon

        color = PERSONA_COLORS.get(cluster_id, '#333333')
        name = PERSONA_NAMES.get(cluster_id, f'Persona {cluster_id}')

        ax.plot(angles, values_shifted, 'o-', linewidth=2.2, color=color,
                label=name, markersize=5, zorder=3)
        ax.fill(angles, values_shifted, alpha=0.08, color=color, zorder=2)

    # ── Legend ──────────────────────────────────────────────────────────
    legend = ax.legend(
        loc='upper left',
        bbox_to_anchor=(-0.15, 1.12),
        fontsize=9,
        frameon=True,
        facecolor='white',
        edgecolor='#cccccc',
        framealpha=0.95,
        ncol=2,
        columnspacing=1.5,
        handlelength=2.0,
    )
    legend.get_frame().set_linewidth(0.8)

    # ── Title ───────────────────────────────────────────────────────────
    fig.suptitle(
        'Behavioral Archetype Fingerprints',
        fontsize=16, fontweight='bold', color='#222222',
        y=0.98
    )
    ax.set_title(
        'Z-Score Profiles of Isolated Cognitive Core Clusters\n(N=2,005 traders · HDBSCAN leaf-25-3)',
        fontsize=10, color='#666666', pad=30
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved radar chart to: {output_path}")


def main():
    # Load data
    print(f"Loading data from {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV)
    print(f"Loaded {len(df)} rows, {len(df['cluster'].unique())} clusters")

    # Ensure features exist
    available = [f for f in BIAS_FEATURES if f in df.columns]
    missing = [f for f in BIAS_FEATURES if f not in df.columns]
    if missing:
        print(f"Warning: Missing features: {missing}")

    # Compute Z-scores
    z_scores = compute_zscores(df, available)
    print("\nZ-Score Matrix (cluster means vs global):")
    print(z_scores.round(2).to_string())

    # Generate radar chart
    make_radar(z_scores, available, OUTPUT_PNG)
    print("\nDone!")


if __name__ == '__main__':
    main()
