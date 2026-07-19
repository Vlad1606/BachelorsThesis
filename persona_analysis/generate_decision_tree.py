"""
Regenerate the surrogate decision tree plot with presentation-quality
formatting: large fonts, clean labels, persona names, no clutter.
Uses pre-computed leaf positions to avoid overlap.

Reads: output/personas/trader_personas.csv
Writes: output/plots/decision_tree.png  (overwrites existing)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, export_text
from matplotlib.patches import FancyBboxPatch
import matplotlib.patheffects as pe

# ── Config ──────────────────────────────────────────────────────────────
OUTPUT_DIR = "output"
INPUT_CSV  = os.path.join(OUTPUT_DIR, "personas", "trader_personas.csv")
OUTPUT_PNG = os.path.join(OUTPUT_DIR, "plots", "decision_tree.png")

BIAS_FEATURES = [
    'disposition_coef', 'holding_asymmetry', 'entry_quality',
    'regret_30s', 'regret_60s', 'holding_time_vol_adj', 'mfe', 'mae',
]

FEATURE_COLS = BIAS_FEATURES

FEATURE_DISPLAY = {
    'disposition_coef':     'Disposition Coef',
    'holding_asymmetry':    'Holding Asymmetry',
    'entry_quality':        'Entry Quality',
    'regret_30s':           'Regret (30s)',
    'regret_60s':           'Regret (60s)',
    'holding_time_vol_adj': 'Holding Time\n(Vol-Adj)',
    'mfe':                  'MFE',
    'mae':                  'MAE',
}

PERSONA_NAMES = {
    0: 'P0: Passive',
    1: 'P1: Hyper-Disp.',
    2: 'P2: Regret-Averse',
    3: 'P3: Reversal',
    4: 'P4: Baseline',
    5: 'P5: Exit-Panic',
    6: 'P6: High-Freq',
    7: 'P7: High-Excursion',
}

PERSONA_COLORS = {
    0: '#6baed6',
    1: '#e6550d',
    2: '#fdae6b',
    3: '#74c476',
    4: '#969696',
    5: '#e377c2',
    6: '#9467bd',
    7: '#17becf',
}


# ── Layout: assign (x, y) to every node using leaf-counting ─────────

def count_leaves(tree, node_id):
    """Count number of leaf descendants (or 1 if node is a leaf)."""
    if tree.children_left[node_id] == tree.children_right[node_id]:
        return 1
    return (count_leaves(tree, tree.children_left[node_id]) +
            count_leaves(tree, tree.children_right[node_id]))


def assign_positions(tree, node_id, depth, leaf_counter, positions, y_per_level):
    """Assign x positions based on leaf indices so leaves are evenly spaced."""
    if tree.children_left[node_id] == tree.children_right[node_id]:
        # Leaf: assign next available x slot
        positions[node_id] = (leaf_counter[0], depth)
        leaf_counter[0] += 1
    else:
        # Internal: recurse children, then center parent above them
        assign_positions(tree, tree.children_left[node_id], depth + 1,
                         leaf_counter, positions, y_per_level)
        assign_positions(tree, tree.children_right[node_id], depth + 1,
                         leaf_counter, positions, y_per_level)
        left_x = positions[tree.children_left[node_id]][0]
        right_x = positions[tree.children_right[node_id]][0]
        positions[node_id] = ((left_x + right_x) / 2, depth)


def draw_node(ax, tree, node_id, positions, n_leaves,
              feature_names, class_names, unique_labels,
              x_margin, x_range, y_top, y_step,
              box_w, box_h):
    """Draw a single node and edges to its children."""
    leaf_x, depth = positions[node_id]
    # Map leaf_x from [0, n_leaves-1] to [x_margin, 1-x_margin]
    if n_leaves > 1:
        x = x_margin + (leaf_x / (n_leaves - 1)) * x_range
    else:
        x = 0.5
    y = y_top - depth * y_step

    feature = tree.feature[node_id]
    threshold = tree.threshold[node_id]
    value = tree.value[node_id][0]
    n_samples = int(tree.n_node_samples[node_id])
    predicted_class = int(np.argmax(value))
    class_label = class_names[predicted_class]
    original_label = unique_labels[predicted_class]

    is_leaf = (tree.children_left[node_id] == tree.children_right[node_id])

    # ── Color ───────────────────────────────────────────────────────
    dominant_pct = value[predicted_class] / value.sum() * 100
    base_color = PERSONA_COLORS.get(original_label, '#aaaaaa')
    alpha = 0.35 + 0.65 * (dominant_pct / 100)
    edge_color = '#333333' if is_leaf else '#666666'

    # ── Text ────────────────────────────────────────────────────────
    if is_leaf:
        node_text = f"{class_label}\nn = {n_samples}"
    else:
        feat_name = feature_names[feature]
        node_text = f"{feat_name}\n≤ {threshold:.3g}  (n={n_samples})"

    # ── Draw box ────────────────────────────────────────────────────
    w = box_w * 1.15 if not is_leaf else box_w
    h = box_h
    bbox = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.008",
        facecolor=base_color, edgecolor=edge_color,
        linewidth=2.0 if is_leaf else 1.5,
        alpha=alpha, zorder=3,
    )
    ax.add_patch(bbox)

    fontsize = 13 if depth < 2 else 12
    ax.text(x, y, node_text, ha='center', va='center',
            fontsize=fontsize, fontweight='bold', color='#111111',
            zorder=4,
            path_effects=[pe.withStroke(linewidth=2.5, foreground='white')])

    # ── Edges to children ───────────────────────────────────────────
    if not is_leaf:
        for child_id in [tree.children_left[node_id],
                         tree.children_right[node_id]]:
            cl_x_raw, cl_depth = positions[child_id]
            if n_leaves > 1:
                cx = x_margin + (cl_x_raw / (n_leaves - 1)) * x_range
            else:
                cx = 0.5
            cy = y_top - cl_depth * y_step
            ax.plot([x, cx], [y - h / 2, cy + box_h / 2],
                    color='#888888', linewidth=1.6, zorder=1)

        # True / False labels at root only
        if depth == 0:
            for child_id, label, color, sign in [
                (tree.children_left[node_id], 'True', '#2ca02c', -1),
                (tree.children_right[node_id], 'False', '#d62728', 1),
            ]:
                cl_x_raw, _ = positions[child_id]
                if n_leaves > 1:
                    cx = x_margin + (cl_x_raw / (n_leaves - 1)) * x_range
                else:
                    cx = 0.5
                cy = y_top - 1 * y_step
                mid_x = (x + cx) / 2
                mid_y = (y + cy) / 2 + 0.01
                ax.text(mid_x, mid_y, label, fontsize=13, color=color,
                        fontweight='bold', ha='center', va='center',
                        bbox=dict(facecolor='white', edgecolor='none',
                                  alpha=0.85, pad=2))

    # ── Recurse ─────────────────────────────────────────────────────
    if not is_leaf:
        draw_node(ax, tree, tree.children_left[node_id], positions,
                  n_leaves, feature_names, class_names, unique_labels,
                  x_margin, x_range, y_top, y_step, box_w, box_h)
        draw_node(ax, tree, tree.children_right[node_id], positions,
                  n_leaves, feature_names, class_names, unique_labels,
                  x_margin, x_range, y_top, y_step, box_w, box_h)


def main():
    print(f"Loading {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV)

    mask = df['cluster'] != -1
    X = df.loc[mask, FEATURE_COLS].fillna(0).copy()
    y = df.loc[mask, 'cluster'].copy()

    print(f"Training surrogate tree on {len(X)} non-noise samples...")

    display_names = [FEATURE_DISPLAY.get(f, f) for f in FEATURE_COLS]
    unique_labels = sorted(y.unique())
    class_names = [PERSONA_NAMES.get(c, f'P{c}') for c in unique_labels]

    tree_clf = DecisionTreeClassifier(max_depth=3, random_state=42)
    tree_clf.fit(X, y)

    rules = export_text(tree_clf, feature_names=display_names)
    print("\nDecision Rules:")
    print(rules)

    # ── Compute layout ──────────────────────────────────────────────
    positions = {}
    leaf_counter = [0]
    assign_positions(tree_clf.tree_, 0, 0, leaf_counter, positions, None)
    n_leaves = leaf_counter[0]
    print(f"Tree has {n_leaves} leaves")

    # ── Plot ────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(28, 14))
    fig.patch.set_facecolor('#fafafa')
    ax.set_facecolor('#fafafa')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    ax.text(0.5, 0.97,
            'Surrogate Decision Tree — Persona Classification',
            fontsize=22, fontweight='bold', color='#222222',
            ha='center', va='top')
    ax.text(0.5, 0.935,
            'Depth-3 approximation of HDBSCAN cluster assignments'
            f' (N={len(X)} non-noise traders)',
            fontsize=13, color='#888888', ha='center', va='top')

    # Layout params
    x_margin = 0.06
    x_range  = 1 - 2 * x_margin
    y_top    = 0.85
    y_step   = 0.20
    box_w    = 0.10
    box_h    = 0.065

    draw_node(ax, tree_clf.tree_, 0, positions, n_leaves,
              display_names, class_names, unique_labels,
              x_margin, x_range, y_top, y_step, box_w, box_h)

    plt.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=180, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"\nSaved presentation tree to: {OUTPUT_PNG}")


if __name__ == '__main__':
    main()
