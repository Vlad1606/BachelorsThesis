"""
Generate a beautiful, high-resolution architectural diagram of the FIFO
Inventory Reconstruction Engine, showing the O(1) Deque matching logic,
VWAP cost basis, and the exit classification rule.

Writes:
- output/plots/fifo_flow.png
- images/fifo_flow.png
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def main():
    # Set up figure
    fig, ax = plt.subplots(figsize=(15, 8.5))
    fig.patch.set_facecolor('#fafafa')
    ax.set_facecolor('#fafafa')
    ax.axis('off')
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)

    # Styling helper
    def draw_box(x, y, w, h, title, content, color, text_color='white', border_color=None, hatch=None):
        if border_color is None:
            border_color = color
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.1",
            facecolor=color, edgecolor=border_color, linewidth=1.5, hatch=hatch
        )
        ax.add_patch(rect)
        ax.text(
            x + w/2, y + h - 0.35, title,
            color=text_color, fontsize=11, fontweight='bold', ha='center', va='center'
        )
        ax.text(
            x + w/2, y + (h - 0.5)/2, content,
            color=text_color, fontsize=9.5, ha='center', va='center', linespacing=1.3
        )

    # ──────────────────────────────────────────────────────────────────
    # Column 1: Input Event Stream (Isolated DB Logs)
    # ──────────────────────────────────────────────────────────────────
    ax.text(2.0, 9.2, "1. EVENT STREAM\n(Isolated DB Fills)", fontsize=13, fontweight='bold', color='#222222', ha='center', va='center')
    
    draw_box(
        0.5, 6.2, 3.0, 1.8,
        "Transaction Event #1",
        "Type: BUY (Maker)\nQty: 10 BTC\nPrice: $60,000\nTime: 10:00:00",
        "#1f77b4"
    )
    draw_box(
        0.5, 3.7, 3.0, 1.8,
        "Transaction Event #2",
        "Type: SELL (Taker)\nQty: 4 BTC\nPrice: $61,000\nTime: 10:05:00",
        "#ff7f0e"
    )
    draw_box(
        0.5, 1.2, 3.0, 1.8,
        "Transaction Event #3",
        "Type: SELL (Taker)\nQty: 8 BTC\nPrice: $62,000\nTime: 10:10:00",
        "#ff7f0e"
    )

    # ──────────────────────────────────────────────────────────────────
    # Column 2: O(1) Python Deque matching
    # ──────────────────────────────────────────────────────────────────
    ax.text(7.0, 9.2, "2. FIFO DEQUE MATCHING ENGINE\n(Stateful Inventory Allocation)", fontsize=13, fontweight='bold', color='#222222', ha='center', va='center')

    # Deque State 1
    draw_box(
        5.2, 6.2, 3.6, 1.8,
        "Queue State (T=10:00:00)",
        "deque([ (10 BTC @ $60k) ])\n\nInventory: Long 10 BTC\nVWAP Basis: $60,000",
        "#e8f4fd", text_color='#1f77b4', border_color='#1f77b4'
    )
    # Deque State 2 (Partial Match)
    draw_box(
        5.2, 3.7, 3.6, 1.8,
        "Queue Match (T=10:05:00)",
        "PopLeft: 4 BTC matched\ndeque([ (6 BTC @ $60k) ])\n\nInventory: Long 6 BTC",
        "#fff5eb", text_color='#e6550d', border_color='#e6550d'
    )
    # Deque State 3 (Reversal / Cross-Over)
    draw_box(
        5.2, 1.2, 3.6, 1.8,
        "Queue Match (T=10:10:00)",
        "PopLeft: Remaining 6 BTC matched\nSurplus short: 2 BTC added\ndeque([ (2 BTC Short @ $62k) ])",
        "#fff5eb", text_color='#e6550d', border_color='#e6550d'
    )

    # ──────────────────────────────────────────────────────────────────
    # Column 3: Reconstructed Metrics
    # ──────────────────────────────────────────────────────────────────
    ax.text(12.5, 9.2, "3. STATEFUL POSITION RECORDS\n(Reconstructed Lifecycles)", fontsize=13, fontweight='bold', color='#222222', ha='center', va='center')

    draw_box(
        10.8, 6.2, 3.4, 1.8,
        "Position #1 (Opened)",
        "Net Position: Long 10 BTC\nUnrealized P&L: $0\nis_exit: False\nCumulative Volume: 10 BTC",
        "#f4fbf4", text_color='#2ca02c', border_color='#2ca02c'
    )
    draw_box(
        10.8, 3.7, 3.4, 1.8,
        "Position #2 (Partial Exit)",
        "Net Position: Long 6 BTC\nRealized P&L: +$4,000\nis_exit: True\nHolding Duration: 300s",
        "#f4fbf4", text_color='#2ca02c', border_color='#2ca02c'
    )
    draw_box(
        10.8, 1.2, 3.4, 1.8,
        "Position #3 (Reversal)",
        "Net Position: Short 2 BTC\nRealized P&L: +$12,000\nis_exit: True\nCrossed 0-line: Full Reversal",
        "#f4fbf4", text_color='#2ca02c', border_color='#2ca02c'
    )

    # Draw a larger rule panel at the bottom center (two-line layout)
    rule_box = patches.FancyBboxPatch(
        (0.5, 0.05), 13.7, 0.95, boxstyle="round,pad=0.1",
        facecolor='#2d3748', edgecolor='#1a202c', linewidth=1.5
    )
    ax.add_patch(rule_box)
    
    # Line 1: Label and LaTeX Formula
    ax.text(
        0.7, 0.72, "EXIT CLASSIFICATION RULE:",
        color='#68d391', fontsize=11, fontweight='bold', ha='left', va='center'
    )
    
    formula_text = r"$\text{is\_exit} = \text{True} \;\Leftrightarrow\; |pos_{\text{after}}| < |pos_{\text{before}}| \;\;\text{OR}\;\; \text{sign}(pos_{\text{before}}) \neq \text{sign}(pos_{\text{after}})$"
    ax.text(
        4.8, 0.72, formula_text,
        color='white', fontsize=11.5, ha='left', va='center'
    )
    
    # Line 2: Plain text explanation spanning the width
    ax.text(
        0.7, 0.32, "→ Triggers dynamically when a trade reduces the absolute size of the position OR reverses its direction (crosses the zero-line).",
        color='#cbd5e0', fontsize=9.5, style='italic', ha='left', va='center'
    )

    # ──────────────────────────────────────────────────────────────────
    # Connective Arrows
    # ──────────────────────────────────────────────────────────────────
    arrow_props = dict(arrowstyle="-|>", color='#718096', linewidth=2, mutation_scale=15)
    
    # Col 1 -> Col 2
    ax.annotate("", xy=(5.0, 7.1), xytext=(3.7, 7.1), arrowprops=arrow_props)
    ax.annotate("", xy=(5.0, 4.6), xytext=(3.7, 4.6), arrowprops=arrow_props)
    ax.annotate("", xy=(5.0, 2.1), xytext=(3.7, 2.1), arrowprops=arrow_props)
    
    # Col 2 -> Col 3
    ax.annotate("", xy=(10.6, 7.1), xytext=(9.0, 7.1), arrowprops=arrow_props)
    ax.annotate("", xy=(10.6, 4.6), xytext=(9.0, 4.6), arrowprops=arrow_props)
    ax.annotate("", xy=(10.6, 2.1), xytext=(9.0, 2.1), arrowprops=arrow_props)

    # Main Title
    plt.suptitle(
        'FIFO Inventory Reconstruction Engine',
        fontsize=18, fontweight='bold', color='#111111', y=0.98
    )
    
    # Save image
    os.makedirs(os.path.join("output", "plots"), exist_ok=True)
    output_png = os.path.join("output", "plots", "fifo_flow.png")
    fig.savefig(output_png, dpi=200, facecolor=fig.get_facecolor(), bbox_inches='tight')
    
    # Copy to images/ directory at project root
    os.makedirs(os.path.join("..", "images"), exist_ok=True)
    images_path = os.path.join("..", "images", "fifo_flow.png")
    fig.savefig(images_path, dpi=200, facecolor=fig.get_facecolor(), bbox_inches='tight')
    
    plt.close()
    print(f"Saved FIFO Flow chart to: {output_png} and {images_path}")

if __name__ == '__main__':
    main()
