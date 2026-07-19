"""
Generate a beautiful, high-resolution, 3-panel scientific diagram
representing the Feature Engineering Preprocessing Funnel:
1. Skewness Compression (Log1p/SymLog)
2. Automated Collinearity Pruning (Pearson Heatmap)
3. Quantile Normalization (Gaussian Mapping)

Writes:
- output/plots/feature_funnel.png
- images/feature_funnel.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Configure style
sns.set_theme(style="white")
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'axes.edgecolor': '#cccccc',
    'axes.linewidth': 0.8,
    'grid.color': '#eeeeee',
    'grid.linestyle': '--',
    'xtick.color': '#555555',
    'ytick.color': '#555555',
})

def main():
    # Set random seed for reproducibility
    np.random.seed(42)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    fig.patch.set_facecolor('#fafafa')
    
    # ──────────────────────────────────────────────────────────────────
    # PANEL 1: Skewness Compression (Log1p/SymLog)
    # ──────────────────────────────────────────────────────────────────
    ax1 = axes[0]
    ax1.set_facecolor('#fafafa')
    
    # Generate skewed lognormal-like data (representing raw trading volumes or PnL)
    raw_data = np.random.lognormal(mean=1.5, sigma=0.8, size=1500)
    transformed_data = np.log1p(raw_data)
    
    # Plot raw data (heavy-tailed)
    sns.kdeplot(raw_data, ax=ax1, color='#e06666', fill=True, alpha=0.4, linewidth=2, label='Raw (Skewed)')
    # Plot transformed data (compressed)
    sns.kdeplot(transformed_data, ax=ax1, color='#1f77b4', fill=True, alpha=0.5, linewidth=2, label='Log1p Transformed')
    
    ax1.set_title("Stage 1: Skewness Compression", fontsize=13, fontweight='bold', pad=15, color='#222222')
    ax1.set_xlabel("Value scale", fontsize=10, color='#444444')
    ax1.set_ylabel("Probability Density", fontsize=10, color='#444444')
    ax1.set_xlim(-1, 20)
    ax1.legend(frameon=True, facecolor='white', edgecolor='#e0e0e0', fontsize=9)
    ax1.grid(True, alpha=0.4)
    
    # Annotation for tail compression
    ax1.annotate('Anomalous Fat Tail\nCompressed', xy=(12, 0.02), xytext=(12, 0.15),
                 arrowprops=dict(facecolor='#444444', shrink=0.08, width=1, headwidth=6, headlength=6),
                 fontsize=9, color='#666666', ha='center')

    # ──────────────────────────────────────────────────────────────────
    # PANEL 2: Collinearity Pruning (Pearson Matrix)
    # ──────────────────────────────────────────────────────────────────
    ax2 = axes[1]
    
    # Create a mock correlation matrix showing collinearity
    features = ['Disp. Coef', 'Regret 30s', 'Regret 60s', 'Holding Time']
    corr_matrix = np.array([
        [1.00,  0.15,  0.12,  0.35],
        [0.15,  1.00,  0.88,  0.08],  # Regret 30s vs Regret 60s is 0.88
        [0.12,  0.88,  1.00,  0.05],
        [0.35,  0.08,  0.05,  1.00]
    ])
    
    df_corr = pd.DataFrame(corr_matrix, columns=features, index=features)
    
    # Draw heatmap
    sns.heatmap(df_corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, 
                ax=ax2, cbar=False, annot_kws={"size": 11, "weight": "bold"}, linewidths=1, linecolor='white')
    
    ax2.set_title("Stage 2: Collinearity Pruning", fontsize=13, fontweight='bold', pad=15, color='#222222')
    
    # Highlight the redundant feature to drop (Regret 60s)
    # Regret 60s is index 2, Regret 30s is index 1
    # We put a red hatch or red outline over the high correlation cell and the column/row representing the pruned feature
    rect_col = plt.Rectangle((2, 0), 1, 4, facecolor='none', edgecolor='#d62728', linewidth=2.5, linestyle='--')
    ax2.add_patch(rect_col)
    
    # Label the pruned column
    ax2.text(2.5, 3.8, 'PRUNED\n(r = 0.88 > 0.85)', color='#d62728', fontsize=9.5, fontweight='bold', ha='center', va='bottom',
             bbox=dict(boxstyle="square,pad=0.3", fc="white", ec="#d62728", lw=1))

    # Adjust labels
    ax2.set_xticklabels(features, fontsize=10, rotation=0)
    ax2.set_yticklabels(features, fontsize=10, rotation=0)

    # ──────────────────────────────────────────────────────────────────
    # PANEL 3: Quantile Normalization (Gaussian Mapping)
    # ──────────────────────────────────────────────────────────────────
    ax3 = axes[3 - 1]
    ax3.set_facecolor('#fafafa')
    
    # Draw empirical step-like distribution and a perfect Gaussian distribution
    empirical_data = np.random.beta(a=0.5, b=0.5, size=1000) * 4 - 2  # U-shaped or non-normal
    gaussian_data = np.random.normal(loc=0.0, scale=1.0, size=1500)
    
    sns.kdeplot(empirical_data, ax=ax3, color='#f59e0b', fill=True, alpha=0.3, linewidth=2, label='Empirical Space')
    sns.kdeplot(gaussian_data, ax=ax3, color='#10b981', fill=True, alpha=0.4, linewidth=2, label='Gaussian Space (N(0,1))')
    
    ax3.set_title("Stage 3: Quantile Normalization", fontsize=13, fontweight='bold', pad=15, color='#222222')
    ax3.set_xlabel("Standardized Z-Score", fontsize=10, color='#444444')
    ax3.set_ylabel("Probability Density", fontsize=10, color='#444444')
    ax3.set_xlim(-4, 4)
    ax3.legend(frameon=True, facecolor='white', edgecolor='#e0e0e0', fontsize=9)
    ax3.grid(True, alpha=0.4)
    
    # Arrow showing the quantile mapping
    ax3.annotate('Quantile Transform', xy=(0.8, 0.28), xytext=(-2.2, 0.28),
                 arrowprops=dict(facecolor='#10b981', shrink=0.08, width=2, headwidth=8, headlength=8),
                 fontsize=10, fontweight='bold', color='#10b981', va='center')

    # ──────────────────────────────────────────────────────────────────
    # MAIN LAYOUT AND TITLES
    # ──────────────────────────────────────────────────────────────────
    plt.suptitle(
        'Feature Engineering & Signal Refining Funnel',
        fontsize=18, fontweight='bold', color='#111111', y=0.98
    )
    
    # Subtitle
    fig.text(
        0.5, 0.91,
        'Three-stage preprocessing pipeline designed to optimize signal extraction and guarantee UMAP/HDBSCAN stability.',
        fontsize=11, color='#555555', ha='center', style='italic'
    )
    
    plt.subplots_adjust(left=0.05, right=0.95, bottom=0.15, top=0.78, wspace=0.25)
    
    # Save directory logic
    os.makedirs(os.path.join("output", "plots"), exist_ok=True)
    output_png = os.path.join("output", "plots", "feature_funnel.png")
    fig.savefig(output_png, dpi=200, facecolor=fig.get_facecolor())
    
    # Copy to images/ directory at project root
    os.makedirs(os.path.join("..", "images"), exist_ok=True)
    images_path = os.path.join("..", "images", "feature_funnel.png")
    fig.savefig(images_path, dpi=200, facecolor=fig.get_facecolor())
    
    plt.close()
    print(f"Saved feature funnel to: {output_png} and {images_path}")

if __name__ == '__main__':
    main()
