"""
Generate a presentation-quality SHAP bar chart showing global feature importance.
Trains XGBoost on bias-only features → cluster labels,
uses SHAP TreeExplainer, then produces a stacked bar chart by persona.

Reads: output/personas/trader_personas.csv
Writes: output/plots/shap_beeswarm.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import xgboost as xgb
import shap

OUTPUT_DIR = "output"
INPUT_CSV  = os.path.join(OUTPUT_DIR, "personas", "trader_personas.csv")
OUTPUT_PNG = os.path.join(OUTPUT_DIR, "plots", "shap_beeswarm.png")

BIAS_FEATURES = [
    'disposition_coef', 'holding_asymmetry', 'entry_quality',
    'regret_30s', 'regret_60s', 'holding_time_vol_adj', 'mfe', 'mae',
]

FEATURE_DISPLAY = {
    'disposition_coef':     'Disposition Coefficient',
    'holding_asymmetry':    'Holding Asymmetry',
    'entry_quality':        'Entry Quality',
    'regret_30s':           'Regret (30s)',
    'regret_60s':           'Regret (60s)',
    'holding_time_vol_adj': 'Holding Time (Vol-Adj)',
    'mfe':                  'Max Favorable Excursion',
    'mae':                  'Max Adverse Excursion',
}

PERSONA_NAMES = {
    0: 'P0', 1: 'P1', 2: 'P2', 3: 'P3',
    4: 'P4', 5: 'P5', 6: 'P6', 7: 'P7',
}

PERSONA_COLORS = {
    0: '#6baed6', 1: '#e6550d', 2: '#fdae6b', 3: '#74c476',
    4: '#969696', 5: '#e377c2', 6: '#9467bd', 7: '#17becf',
}


def main():
    print(f"Loading {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV)

    mask = df['cluster'] != -1
    X = df.loc[mask, BIAS_FEATURES].fillna(0).copy()
    y = df.loc[mask, 'cluster'].copy()

    unique_classes = np.sort(y.unique())
    class_map = {orig: i for i, orig in enumerate(unique_classes)}
    y_mapped = y.map(class_map)

    display_names = [FEATURE_DISPLAY[f] for f in BIAS_FEATURES]
    X.columns = display_names

    print(f"Training XGBoost on {len(X)} samples, {len(unique_classes)} classes...")

    try:
        model = xgb.XGBClassifier(
            use_label_encoder=False, eval_metric='mlogloss',
            device="cuda", tree_method="hist",
            n_estimators=200, max_depth=6, random_state=42
        )
        model.fit(X, y_mapped)
        print("   -> Trained on GPU.")
    except Exception:
        model = xgb.XGBClassifier(
            use_label_encoder=False, eval_metric='mlogloss',
            n_jobs=-1, n_estimators=200, max_depth=6, random_state=42
        )
        model.fit(X, y_mapped)

    print("Computing SHAP values...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)  # list of arrays, one per class

    # ── Compute mean(|SHAP|) per feature per class ──────────────────
    n_features = len(display_names)
    n_classes = len(unique_classes)

    # shap_values is a list of (n_samples, n_features) arrays
    mean_abs_shap = np.zeros((n_classes, n_features))
    for c_idx in range(n_classes):
        mean_abs_shap[c_idx] = np.abs(shap_values[c_idx]).mean(axis=0)

    # Total importance per feature (for sorting)
    total_importance = mean_abs_shap.sum(axis=0)
    sort_idx = np.argsort(total_importance)[::-1]  # descending

    sorted_names = [display_names[i] for i in sort_idx]
    sorted_shap = mean_abs_shap[:, sort_idx]

    # ── Plot: horizontal stacked bar chart ──────────────────────────
    fig, ax = plt.subplots(figsize=(14, 7))
    fig.patch.set_facecolor('#fafafa')
    ax.set_facecolor('#fafafa')

    y_pos = np.arange(n_features)
    left = np.zeros(n_features)

    for c_idx in range(n_classes):
        orig_label = unique_classes[c_idx]
        color = PERSONA_COLORS.get(orig_label, '#aaaaaa')
        label = PERSONA_NAMES.get(orig_label, f'P{orig_label}')
        ax.barh(y_pos, sorted_shap[c_idx], left=left,
                color=color, edgecolor='white', linewidth=0.5,
                label=label, height=0.65)
        left += sorted_shap[c_idx]

    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_names, fontsize=13, fontweight='bold')
    ax.invert_yaxis()

    ax.set_xlabel('mean(|SHAP value|)  —  Attribution to Cluster Separation',
                  fontsize=13, labelpad=10, color='#444444')
    ax.set_title('SHAP Feature Attribution — Global Importance by Persona',
                 fontsize=18, fontweight='bold', color='#222222', pad=18)

    ax.grid(True, axis='x', linestyle='--', alpha=0.25, color='#cccccc')
    ax.tick_params(axis='x', labelsize=11, colors='#666666')
    for spine in ax.spines.values():
        spine.set_color('#dddddd')

    # Legend
    legend = ax.legend(
        loc='lower right', fontsize=10, frameon=True,
        facecolor='white', edgecolor='#cccccc', framealpha=0.92,
        ncol=4, columnspacing=1.0, title='Persona', title_fontsize=11,
    )
    legend.get_frame().set_linewidth(0.6)

    plt.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=200, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close('all')
    print(f"\nSaved SHAP bar chart to: {OUTPUT_PNG}")


if __name__ == '__main__':
    main()
