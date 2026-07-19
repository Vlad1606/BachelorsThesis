"""
Generate a beautiful, high-resolution architectural diagram of the
End-to-End Containerized Architecture Pipeline:
1. PostgreSQL Database (Docker Service: db)
2. Python Processing Backend (Docker Service: backend) with Concurrency Executors
3. React/Vite/TS SPA (Docker Service: frontend)

Writes:
- output/plots/pipeline_flow.png
- images/pipeline_flow.png
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def main():
    # Set up figure
    fig, ax = plt.subplots(figsize=(16, 9))
    fig.patch.set_facecolor('#fafafa')
    ax.set_facecolor('#fafafa')
    ax.axis('off')
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)

    # ──────────────────────────────────────────────────────────────────
    # Helper functions for shapes
    # ──────────────────────────────────────────────────────────────────
    def draw_container(x, y, w, h, label, bg_color, border_color):
        # Draw dashed docker container boundary
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.1",
            facecolor=bg_color, edgecolor=border_color, linewidth=2.0, linestyle='--'
        )
        ax.add_patch(rect)
        # Label container at top left
        ax.text(
            x + 0.3, y + h - 0.2, label,
            color=border_color, fontsize=11, fontweight='bold', ha='left', va='center'
        )

    def draw_component(x, y, w, h, title, content, fill_color, text_color='#ffffff', border_color=None):
        if border_color is None:
            border_color = fill_color
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08",
            facecolor=fill_color, edgecolor=border_color, linewidth=1.2
        )
        ax.add_patch(rect)
        ax.text(
            x + w/2, y + h - 0.25, title,
            color=text_color, fontsize=10, fontweight='bold', ha='center', va='center'
        )
        ax.text(
            x + w/2, y + (h - 0.4)/2, content,
            color=text_color, fontsize=8.5, ha='center', va='center', linespacing=1.2
        )

    # ──────────────────────────────────────────────────────────────────
    # Docker Service 1: Database (db)
    # ──────────────────────────────────────────────────────────────────
    draw_container(0.4, 0.8, 3.8, 7.8, "Docker Service: db (PostgreSQL 15)", "#edf2f7", "#3182ce")
    
    # 4 Tables inside DB
    draw_component(
        0.7, 6.4, 3.2, 1.4,
        "fact_deals",
        "Tick-level execution events\n(Direction, Price, Volume)",
        "#3182ce"
    )
    draw_component(
        0.7, 4.6, 3.2, 1.4,
        "fact_orderbook_snapshots",
        "Order book state updates\n(Bid, Ask, Mid @ T+30s)",
        "#3182ce"
    )
    draw_component(
        0.7, 2.8, 3.2, 1.4,
        "fact_trader_metrics",
        "Pre-aggregated session KPIs\n(Used for activity filter)",
        "#3182ce"
    )
    draw_component(
        0.7, 1.0, 3.2, 1.4,
        "dim_trader",
        "Trader metadata table\n(Is Human: type = 0)",
        "#3182ce"
    )

    # ──────────────────────────────────────────────────────────────────
    # Docker Service 2: Python Backend (backend)
    # ──────────────────────────────────────────────────────────────────
    draw_container(5.0, 0.8, 6.0, 7.8, "Docker Service: backend-api (Python 3.12)", "#f7fafc", "#dd6b20")

    # Ingestion layer (ThreadPoolExecutor)
    draw_component(
        5.4, 5.8, 5.2, 1.8,
        "ThreadPoolExecutor (10 Workers)",
        "I/O-Bound Parallel Ingestion:\n- Runs 3 optimized queries concurrently\n- Fetches database slices into Pandas DataFrames",
        "#e53e3e"
    )
    
    # Processing layer (ProcessPoolExecutor)
    draw_component(
        5.4, 3.2, 5.2, 2.0,
        "ProcessPoolExecutor (20 Workers)",
        "CPU-Bound Feature Engineering Funnel:\n- Stateful FIFO reconstruction via O(1) Deque\n- Skewness Compression & Pearson Pruning\n- Normalization into 13-dimensional vectors",
        "#38a169"
    )
    
    # API endpoints (FastAPI)
    draw_component(
        5.4, 1.0, 5.2, 1.6,
        "FastAPI Server API",
        "REST Endpoints (JSON serialization):\n- Exposes Persona Clusters & Metric Matrices\n- Delivers individual stress-audit scorecards",
        "#718096"
    )

    # ──────────────────────────────────────────────────────────────────
    # Docker Service 3: Frontend SPA (frontend)
    # ──────────────────────────────────────────────────────────────────
    draw_container(11.8, 0.8, 3.8, 7.8, "Docker Service: frontend (Vite SPA)", "#edf2f7", "#805ad5")

    # 3 SPA Components
    draw_component(
        12.1, 5.8, 3.2, 1.8,
        "Interactive UMAP Manifold",
        "Renders 3D/2D scatter plots of\nbehavioral clusters with\nreal-time filtering options.",
        "#805ad5"
    )
    draw_component(
        12.1, 3.4, 3.2, 1.8,
        "Trainee Stress Audits",
        "Visualizes individual bias metrics,\nrealized/unrealized P&L profiles,\nand performance scorecards.",
        "#805ad5"
    )
    draw_component(
        12.1, 1.0, 3.2, 1.8,
        "SHAP Feature Importance",
        "Displays global/local Shapley value\ncontributions driving cluster\nassignments and stress reactions.",
        "#805ad5"
    )

    # ──────────────────────────────────────────────────────────────────
    # Connective Arrows and Labels
    # ──────────────────────────────────────────────────────────────────
    # PostgreSQL -> ThreadPool
    ax.annotate(
        "", xy=(5.3, 6.7), xytext=(4.3, 6.7),
        arrowprops=dict(facecolor='#4a5568', shrink=0.02, width=1.5, headwidth=7, headlength=7)
    )
    ax.text(
        4.8, 6.85, "3 Queries\nacross 4 tables",
        fontsize=9, fontweight='bold', color='#4a5568', ha='center', va='bottom'
    )
    
    # ThreadPool -> ProcessPool
    ax.annotate(
        "", xy=(8.0, 5.3), xytext=(8.0, 5.7),
        arrowprops=dict(facecolor='#4a5568', shrink=0.02, width=1.5, headwidth=7, headlength=7)
    )
    ax.text(
        8.2, 5.5, "In-Memory DataFrames",
        fontsize=9, fontweight='bold', color='#4a5568', ha='left', va='center'
    )

    # ProcessPool -> FastAPI
    ax.annotate(
        "", xy=(8.0, 2.7), xytext=(8.0, 3.1),
        arrowprops=dict(facecolor='#4a5568', shrink=0.02, width=1.5, headwidth=7, headlength=7)
    )
    ax.text(
        8.2, 2.9, "Calculated Metrics & Personas",
        fontsize=9, fontweight='bold', color='#4a5568', ha='left', va='center'
    )

    # FastAPI -> React Frontend
    ax.annotate(
        "", xy=(11.7, 1.8), xytext=(11.1, 1.8),
        arrowprops=dict(facecolor='#4a5568', shrink=0.02, width=1.5, headwidth=7, headlength=7)
    )
    ax.text(
        11.4, 2.0, "HTTP REST\nJSON API",
        fontsize=9, fontweight='bold', color='#4a5568', ha='center', va='bottom'
    )

    # Main Title
    plt.suptitle(
        'Containerized System Architecture & Processing Pipeline',
        fontsize=18, fontweight='bold', color='#111111', y=0.98
    )
    
    # Subtitle
    fig.text(
        0.5, 0.92,
        'Three-tier Dockerized architecture showing parallel DB fetching, multi-process trade lifecycle reconstruction, and client SPA visualization.',
        fontsize=11, color='#555555', ha='center', style='italic'
    )

    # Save image
    os.makedirs(os.path.join("output", "plots"), exist_ok=True)
    output_png = os.path.join("output", "plots", "pipeline_flow.png")
    fig.savefig(output_png, dpi=200, facecolor=fig.get_facecolor(), bbox_inches='tight')
    
    # Copy to images/ directory at project root
    os.makedirs(os.path.join("..", "images"), exist_ok=True)
    images_path = os.path.join("..", "images", "pipeline_flow.png")
    fig.savefig(images_path, dpi=200, facecolor=fig.get_facecolor(), bbox_inches='tight')
    
    plt.close()
    print(f"Saved Pipeline Flow chart to: {output_png} and {images_path}")

if __name__ == '__main__':
    main()
