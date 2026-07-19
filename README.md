# Persona Analysis

A full-stack data pipeline and interactive dashboard for clustering traders into behavioral personas from simulated market data ([VegaSimulator](https://github.com/Vlad1606)). The system extracts trading metrics from PostgreSQL, engineers behavioral features (including psychological biases), clusters traders using HDBSCAN or KMeans, and explains the resulting personas with SHAP and XGBoost.

## Features

- **Automated ETL** — SQL views extract trader-level metrics from raw simulation data
- **Behavioral Bias Detection** — Disposition effect, holding asymmetry, entry quality (market timing), and counterfactual regret analysis
- **Unsupervised Clustering** — HDBSCAN (density-based) or KMeans with automatic K selection via silhouette scores
- **Explainability** — SHAP beeswarm plots and XGBoost feature importance to explain *why* each persona was formed
- **Interactive Dashboard** — TypeScript + Vite SPA with Chart.js visualizations, trader search, and live pipeline execution
- **Dockerized Infrastructure** — Source DB, analytics DB, and analysis app containerized with Docker Compose

## Architecture

```
┌──────────────┐     ETL Views     ┌───────────────┐
│  Source DB   │ ──────────────▶   │  Analytics DB │
│  (Postgres)  │                   │  (Postgres)   │
└──────────────┘                   └───────┬───────┘
                                           │
                                    data_loader.py
                                  bias_data_loader.py
                                           │
                                           ▼
                                  ┌─────────────────┐
                                  │  analyze_personas│
                                  │     .py          │
                                  │                  │
                                  │  Clustering      │
                                  │  Explainability  │
                                  │  Visualizations  │
                                  │  Reporting       │
                                  └────────┬────────┘
                                           │
                                     output/ CSVs,
                                     plots, HTML
                                           │
                                           ▼
                              ┌────────────────────────┐
                              │  Flask API (api.py)     │
                              │  serves JSON + static   │
                              └────────────┬───────────┘
                                           │
                                           ▼
                              ┌────────────────────────┐
                              │  Vite Frontend          │
                              │  Dashboard, Clusters,   │
                              │  Trader Lookup, Bias,   │
                              │  Pipeline Runner        │
                              └────────────────────────┘
```

## Quick Start

### Prerequisites

- **Docker Desktop** (or Docker Engine + Compose)
- **Python 3.12+**
- **Node.js 18+** (for the frontend)

### 1. Start the Databases

```bash
docker compose up -d source_db analytics_db
```

This exposes:
- Source DB on port `5440`
- Analytics DB on port `5441`

### 2. Import Data

If you have a database dump from VegaSimulator:

```bash
chmod +x persona_analysis/import_data.sh
./persona_analysis/import_data.sh sim_analysis_large /path/to/your/dump_file.sql
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Analysis Pipeline

```bash
export DB_NAME=sim_analysis_large
export DB_PORT=5441
export DB_USER=analyst
export DB_PASSWORD=secure_password

python persona_analysis/analyze_personas.py --level trader --clustering-algo hdbscan
```

Output files (CSVs, plots, interactive HTML) are written to `persona_analysis/output/`.

### 5. Start the API Server

```bash
python api.py
```

The Flask API starts on `http://localhost:5005`.

### 6. Start the Frontend

```bash
cd frontend
npm install
npm run dev
```

The dashboard is available at `http://localhost:5173`.

## Running with Docker (Alternative)

To run the full stack without installing Python locally:

```bash
docker compose build app
docker compose up
```

## CLI Options

| Flag | Description | Default |
|---|---|---|
| `--level` | `trader` (per session) or `user` (aggregated history) | `trader` |
| `--clustering-algo` | `hdbscan` (density-based) or `kmeans` (auto K) | `hdbscan` |
| `--room-ids` | Filter specific rooms, e.g. `--room-ids 101,102` | All rooms |
| `--output-dir` | Directory for reports and plots | `output` |
| `--k-min` | Minimum K for KMeans search | 2 |
| `--k-max` | Maximum K for KMeans search | 10 |
| `--min-trades` | Minimum trades to include a trader | 1 |

## Project Structure

```
├── api.py                          # Flask API server
├── docker-compose.yml              # Multi-container setup
├── Dockerfile                      # Python app container
├── requirements.txt                # Python dependencies
├── data/
│   └── etl_create_views.sql        # SQL views for feature extraction
├── persona_analysis/
│   ├── analyze_personas.py         # Main pipeline orchestrator
│   ├── data_loader.py              # Trader metrics fetcher
│   ├── bias_data_loader.py         # Parallel bias calculation engine
│   ├── bias_metrics.py             # Disposition, regret, entry quality
│   ├── clustering.py               # UMAP + HDBSCAN / KMeans
│   ├── explainability.py           # SHAP + XGBoost explanations
│   ├── reporting.py                # Markdown report generation
│   ├── visualizations.py           # Plots and interactive HTML
│   └── generate_*.py               # Standalone visualization scripts
└── frontend/
    ├── src/
    │   ├── pages/                  # Dashboard, Clusters, Trader, Bias, etc.
    │   ├── api.ts                  # API client
    │   └── main.ts                 # App entry point
    ├── package.json
    └── vite.config.ts
```

## Tech Stack

**Backend:** Python 3.12, Flask, pandas, scikit-learn, HDBSCAN, UMAP, XGBoost, SHAP, Plotly

**Frontend:** TypeScript, Vite, Chart.js

**Infrastructure:** Docker, PostgreSQL 15
