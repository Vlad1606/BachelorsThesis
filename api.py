"""
Persona Analysis — API Server
Serves pre-computed analysis output as JSON/HTML for the frontend dashboard.
Provides pipeline execution and live status monitoring.
"""

import os
import sys
import json
import math
import time
import threading
import subprocess
import markdown
import pandas as pd
from flask import Flask, jsonify, request, send_file, abort, send_from_directory
from flask_cors import CORS

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OUTPUT_DIR = os.environ.get("PA_OUTPUT_DIR",
    os.path.join(os.path.dirname(__file__), "persona_analysis", "output"))
PERSONAS_DIR = os.path.join(OUTPUT_DIR, "personas")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "frontend", "dist")
PIPELINE_SCRIPT = os.path.join(os.path.dirname(__file__),
    "persona_analysis", "analyze_personas.py")

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
CORS(app)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read_csv(filename, subdir=None):
    """Read a CSV from the output directory and return as DataFrame."""
    if subdir is None:
        subdir = PERSONAS_DIR
    path = os.path.join(subdir, filename)
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    # Replace NaN with None for clean JSON serialization
    df = df.where(df.notna(), None)
    return df


def _find_personas_csv():
    """Auto-detect the personas CSV file (trader or user level)."""
    for candidate in ["trader_personas.csv", "user_personas.csv"]:
        path = os.path.join(PERSONAS_DIR, candidate)
        if os.path.exists(path):
            return candidate
    return None


def _df_to_json(df):
    """Convert a DataFrame to a JSON-serializable list of dicts."""
    records = df.to_dict(orient="records")
    # Convert any remaining NaN/inf to None
    for record in records:
        for k, v in record.items():
            if isinstance(v, float) and (pd.isna(v) or math.isinf(v)):
                record[k] = None
    return records


# ---------------------------------------------------------------------------
# Preload data on startup for fast responses
# ---------------------------------------------------------------------------

_personas_df = None
_clusters_df = None
_features_df = None
_data_level = None 


def _load_data():
    global _personas_df, _clusters_df, _features_df, _data_level
    personas_file = _find_personas_csv()
    if personas_file:
        _personas_df = _read_csv(personas_file)
        _data_level = "user" if "user_" in personas_file else "trader"
    else:
        _personas_df = None
        _data_level = None
    _clusters_df = _read_csv("cluster_profiles.csv")
    _features_df = _read_csv("feature_importance_xgb.csv")


_load_data()


# ---------------------------------------------------------------------------
# Pipeline execution state
# ---------------------------------------------------------------------------

_pipeline_lock = threading.Lock()
_pipeline_state = {
    "status": "idle",   
    "started_at": None,
    "finished_at": None,
    "log": "",
    "error": None,
    "config": None,
    "pid": None,
}


def _run_pipeline_thread(config):
    """Run the analysis pipeline in a background thread."""
    global _pipeline_state

    # Build CLI arguments
    cmd = [sys.executable, PIPELINE_SCRIPT]

    output_dir = os.path.join(os.path.dirname(__file__), "persona_analysis", "output")
    cmd.extend(["--output-dir", output_dir])

    if config.get("level"):
        cmd.extend(["--level", config["level"]])
    if config.get("room_ids"):
        cmd.extend(["--room-ids", config["room_ids"]])
    if config.get("clustering_algo"):
        cmd.extend(["--clustering-algo", config["clustering_algo"]])
    if config.get("k_min") is not None:
        cmd.extend(["--k-min", str(config["k_min"])])
    if config.get("k_max") is not None:
        cmd.extend(["--k-max", str(config["k_max"])])
    if config.get("min_trades") is not None:
        cmd.extend(["--min-trades", str(config["min_trades"])])

    # Inherit env vars (DB_HOST, DB_NAME, etc.) from current process
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    # Ensure PYTHONPATH includes the persona_analysis directory
    pa_dir = os.path.join(os.path.dirname(__file__), "persona_analysis")
    env["PYTHONPATH"] = pa_dir + os.pathsep + env.get("PYTHONPATH", "")

    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
            cwd=pa_dir,
        )

        with _pipeline_lock:
            _pipeline_state["pid"] = process.pid

        # Stream output line by line
        for line in process.stdout:
            with _pipeline_lock:
                _pipeline_state["log"] += line

        process.wait()

        with _pipeline_lock:
            if process.returncode == 0:
                _pipeline_state["status"] = "completed"
                _pipeline_state["log"] += "\n✓ Pipeline completed successfully.\n"
                # Hot-reload data
                _load_data()
            else:
                _pipeline_state["status"] = "error"
                _pipeline_state["error"] = f"Process exited with code {process.returncode}"
                _pipeline_state["log"] += f"\n✗ Pipeline failed (exit code {process.returncode}).\n"
            _pipeline_state["finished_at"] = time.time()
            _pipeline_state["pid"] = None

    except Exception as e:
        with _pipeline_lock:
            _pipeline_state["status"] = "error"
            _pipeline_state["error"] = str(e)
            _pipeline_state["finished_at"] = time.time()
            _pipeline_state["pid"] = None


# ---------------------------------------------------------------------------
# API Routes — Data
# ---------------------------------------------------------------------------

@app.route("/api/stats")
def stats():
    """Summary statistics for the dashboard hero row."""
    if _personas_df is None:
        return jsonify({"error": "No data loaded"}), 404

    df = _personas_df
    total = len(df)
    clusters = sorted([c for c in df["cluster"].unique() if c != -1])
    noise_count = len(df[df["cluster"] == -1])
    noise_pct = round(noise_count / total * 100, 1) if total else 0

    # Top feature driver
    top_feature = None
    if _features_df is not None and not _features_df.empty:
        top_feature = _features_df.iloc[0]["Feature"]

    # Cluster distribution
    cluster_dist = (
        df["cluster"]
        .value_counts()
        .sort_index()
        .to_dict()
    )
    # Convert keys to int for JSON
    cluster_dist = {int(k): int(v) for k, v in cluster_dist.items()}

    return jsonify({
        "total_traders": total,
        "cluster_count": len(clusters),
        "noise_count": noise_count,
        "noise_pct": noise_pct,
        "top_feature": top_feature,
        "cluster_distribution": cluster_dist,
        "data_level": _data_level,
    })


@app.route("/api/personas")
def personas():
    """Full trader personas data. Optional ?cluster=N filter."""
    if _personas_df is None:
        return jsonify({"error": "No data loaded"}), 404

    df = _personas_df.copy()

    # Optional cluster filter
    cluster_filter = request.args.get("cluster")
    if cluster_filter is not None:
        try:
            cluster_filter = int(cluster_filter)
            df = df[df["cluster"] == cluster_filter]
        except ValueError:
            pass

    return jsonify(_df_to_json(df))


@app.route("/api/clusters")
def clusters():
    """Cluster profiles (mean feature values per cluster)."""
    if _clusters_df is None:
        return jsonify({"error": "No cluster profiles found"}), 404
    return jsonify(_df_to_json(_clusters_df))


@app.route("/api/features")
def features():
    """Feature importance rankings from XGBoost."""
    if _features_df is None:
        return jsonify({"error": "No feature importance data found"}), 404
    return jsonify(_df_to_json(_features_df))


@app.route("/api/report")
def report():
    """Persona report rendered from Markdown to HTML."""
    report_path = os.path.join(PERSONAS_DIR, "PERSONA_REPORT.md")
    if not os.path.exists(report_path):
        return jsonify({"error": "Report not found"}), 404

    with open(report_path, "r") as f:
        md_content = f.read()

    html = markdown.markdown(md_content, extensions=["tables", "fenced_code"])
    return jsonify({"markdown": md_content, "html": html})


@app.route("/api/rules")
def rules():
    """Decision tree rules as plain text."""
    rules_path = os.path.join(PERSONAS_DIR, "decision_rules.txt")
    if not os.path.exists(rules_path):
        return jsonify({"error": "Decision rules not found"}), 404

    with open(rules_path, "r") as f:
        content = f.read()

    return jsonify({"rules": content})


@app.route("/api/audit")
def audit():
    """Feature quality audit."""
    audit_path = os.path.join(PERSONAS_DIR, "feature_audit.txt")
    if not os.path.exists(audit_path):
        return jsonify({"error": "Audit file not found"}), 404

    with open(audit_path, "r") as f:
        content = f.read()

    return jsonify({"audit": content})


@app.route("/api/trader/<int:trader_id>")
def trader(trader_id):
    """Single trader data by trader_id, plus cluster context."""
    if _personas_df is None:
        return jsonify({"error": "No data loaded"}), 404

    row = _personas_df[_personas_df["trader_id"] == trader_id]
    if row.empty:
        return jsonify({"error": f"Trader {trader_id} not found"}), 404

    trader_data = _df_to_json(row)[0]

    # Add cluster context (cluster average for comparison)
    cluster_id = trader_data.get("cluster")
    cluster_avg = None
    if _clusters_df is not None and cluster_id is not None:
        cluster_row = _clusters_df[_clusters_df["cluster"] == cluster_id]
        if not cluster_row.empty:
            cluster_avg = _df_to_json(cluster_row)[0]

    return jsonify({
        "trader": trader_data,
        "cluster_average": cluster_avg,
    })


@app.route("/api/search")
def search():
    """Search traders by username or ID. ?q=searchterm"""
    if _personas_df is None:
        return jsonify({"error": "No data loaded"}), 404

    q = request.args.get("q", "").strip()
    if not q:
        return jsonify([])

    df = _personas_df

    # Try numeric search (trader_id or user_id)
    try:
        num = int(q)
        matches = df[(df["trader_id"] == num) | (df["user_id"] == num)]
    except ValueError:
        # Text search on username
        if "username" in df.columns:
            matches = df[df["username"].astype(str).str.contains(q, case=False, na=False)]
        else:
            matches = pd.DataFrame()

    # Limit results
    matches = matches.head(50)
    return jsonify(_df_to_json(matches))


@app.route("/api/plots/<path:filename>")
def plots(filename):
    """Serve static plot images."""
    # Check in plots dir first, then distributions subdir
    for search_dir in [PLOTS_DIR, os.path.join(PLOTS_DIR, "distributions")]:
        filepath = os.path.join(search_dir, filename)
        if os.path.exists(filepath):
            return send_file(filepath)
    abort(404)


@app.route("/api/interactive/<path:filename>")
def interactive(filename):
    """Serve interactive Plotly HTML files."""
    filepath = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(filepath):
        abort(404)
    return send_file(filepath)


# ---------------------------------------------------------------------------
# API Routes — Pipeline Execution
# ---------------------------------------------------------------------------

@app.route("/api/run", methods=["POST"])
def run_pipeline():
    """Start the analysis pipeline with given configuration."""
    with _pipeline_lock:
        if _pipeline_state["status"] == "running":
            return jsonify({
                "error": "Pipeline is already running",
                "started_at": _pipeline_state["started_at"],
            }), 409

    config = request.get_json(silent=True) or {}
    # Validate inputs
    level = config.get("level", "trader")
    if level not in ("trader", "user"):
        return jsonify({"error": "level must be 'trader' or 'user'"}), 400

    algo = config.get("clustering_algo", "hdbscan")
    if algo not in ("hdbscan", "kmeans"):
        return jsonify({"error": "clustering_algo must be 'hdbscan' or 'kmeans'"}), 400

    # Reset state
    with _pipeline_lock:
        _pipeline_state["status"] = "running"
        _pipeline_state["started_at"] = time.time()
        _pipeline_state["finished_at"] = None
        _pipeline_state["log"] = ""
        _pipeline_state["error"] = None
        _pipeline_state["config"] = config
        _pipeline_state["pid"] = None

    # Launch in background thread
    thread = threading.Thread(target=_run_pipeline_thread, args=(config,), daemon=True)
    thread.start()

    return jsonify({
        "message": "Pipeline started",
        "config": config,
    })


@app.route("/api/run/status")
def run_status():
    """Get the current pipeline execution status and log output."""
    with _pipeline_lock:
        state = {
            "status": _pipeline_state["status"],
            "started_at": _pipeline_state["started_at"],
            "finished_at": _pipeline_state["finished_at"],
            "log": _pipeline_state["log"],
            "error": _pipeline_state["error"],
            "config": _pipeline_state["config"],
        }
        # Include elapsed time if running
        if state["status"] == "running" and state["started_at"]:
            state["elapsed_seconds"] = round(time.time() - state["started_at"], 1)

    return jsonify(state)


@app.route("/api/reload", methods=["POST"])
def reload_data():
    """Hot-reload data from disk without re-running the pipeline."""
    _load_data()
    loaded = _personas_df is not None
    count = len(_personas_df) if loaded else 0
    return jsonify({
        "reloaded": loaded,
        "traders_loaded": count,
        "data_level": _data_level,
    })


# ---------------------------------------------------------------------------
# Frontend serving (production)
# ---------------------------------------------------------------------------

@app.route("/")
def serve_frontend():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/<path:path>")
def serve_static(path):
    file_path = os.path.join(FRONTEND_DIR, path)
    if os.path.exists(file_path):
        return send_from_directory(FRONTEND_DIR, path)
    # SPA fallback: serve index.html for client-side routing
    return send_from_directory(FRONTEND_DIR, "index.html")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"Persona Analysis API")
    print(f"   Output dir: {OUTPUT_DIR}")
    if _personas_df is not None:
        print(f"   Loaded {len(_personas_df)} traders ({_data_level} level)")
    else:
        print("   No trader data found in output/")
    print(f"   Starting server on http://localhost:5005")
    app.run(debug=True, port=5005)
