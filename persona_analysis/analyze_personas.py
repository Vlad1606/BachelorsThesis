import os
import argparse
import pandas as pd
import warnings
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Reproducibility: fix global seed so pipeline runs are deterministic
GLOBAL_SEED = 42
np.random.seed(GLOBAL_SEED)


from data_loader import fetch_data, get_db_connection
from clustering import run_clustering, optimize_kmeans
from explainability import explain_clusters
from visualizations import (
    plot_personas, 
    plot_3d_personas, 
    generate_interactive_universe, 
    generate_interactive_splom,
    plot_granular_distributions
)
from reporting import (
    audit_feature_quality, 
    generate_persona_report
)
from user_analytics import aggregate_user_data, calculate_user_consistency_score

# Configuration
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "personas"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "plots"), exist_ok=True)

warnings.filterwarnings('ignore')

def fetch_usernames_sql(user_ids):
    """SQL Username Fetch (Custom or Standard)"""
    if not user_ids:
        return {}
        
    conn = get_db_connection()
    if not conn:
        return {}
        
    try:
        query = "SELECT id, username FROM users_user WHERE id IN %s"
        df = pd.read_sql_query(query, conn, params=(tuple(user_ids),))
        return dict(zip(df['id'], df['username']))
    except Exception:
        conn.rollback() # Reset transaction before fallback
        try:
            query = "SELECT id, username FROM auth_user WHERE id IN %s"
            df = pd.read_sql_query(query, conn, params=(tuple(user_ids),))
            return dict(zip(df['id'], df['username']))
        except Exception as e:
            print(f"Could not fetch usernames via SQL: {e}")
            conn.rollback()
            return {}
    finally:
        conn.close()

def analyze_personas():
    parser = argparse.ArgumentParser(description="Analyze trader personas (Standalone - No Django).")
    parser.add_argument("--room-ids", type=str, help="Comma-separated List of Room IDs to process", default=None)
    parser.add_argument("--level", type=str, choices=['trader', 'user'], default='trader', help="Analysis level: 'trader' (per session) or 'user' (aggregated history)")
    parser.add_argument("--clustering-algo", type=str, choices=['hdbscan', 'kmeans'], default='hdbscan', help="Clustering algorithm to use. 'kmeans' uses optimized K selection.")
    parser.add_argument('--output-dir', type=str, default='output', help='Directory for output files')
    parser.add_argument("--k-min", type=int, default=3, help="Min K for KMeans optimization")
    parser.add_argument("--k-max", type=int, default=20, help="Max K for KMeans optimization")
    parser.add_argument("--min-trades", type=int, default=10, help="Minimum number of deals to be included in analysis")
    parser.add_argument("--hdbscan-min-cluster-size", type=int, default=None, help="HDBSCAN min_cluster_size. Defaults: 25 for trader, 15 for user.")
    parser.add_argument("--hdbscan-min-samples", type=int, default=None, help="HDBSCAN min_samples. Defaults: 3 for trader, 2 for user.")
    parser.add_argument("--hdbscan-epsilon", type=float, default=0.0, help="HDBSCAN cluster_selection_epsilon threshold.")
    parser.add_argument("--hdbscan-selection-method", type=str, choices=['eom', 'leaf'], default='leaf', help="HDBSCAN cluster_selection_method ('eom' or 'leaf').")
    args = parser.parse_args()

    # Determine Rooms
    room_ids_filter = []
    if args.room_ids:
        try:
            room_ids_filter = [int(x.strip()) for x in args.room_ids.split(',')]
            print(f"Filtering by Room IDs: {room_ids_filter}")
        except ValueError:
            print("Invalid room IDs provided. Must be integers.")
            return

    # Load Data
    print(f"Fetching data from database (Standalone)...")
    raw_df = fetch_data(room_ids=room_ids_filter)
    
    if raw_df is None or raw_df.empty:
        print("No active trader data found.")
        return
        
    print(f"Loaded {len(raw_df)} active trader sessions.")

    # Apply minimum trade count filtering to exclude passive/inactive traders
    if args.min_trades > 0:
        if 'client_deals_count' in raw_df.columns:
            print(f"Filtering out passive traders with fewer than {args.min_trades} deals...")
            before_len = len(raw_df)
            raw_df = raw_df[raw_df['client_deals_count'] >= args.min_trades].copy()
            print(f"   -> Retained {len(raw_df)} of {before_len} sessions ({len(raw_df)/before_len*100:.1f}%).")
            if raw_df.empty:
                print("Error: No sessions met the minimum trade count filter.")
                return

    print("Anonymizing usernames...")
    unique_user_ids = sorted(raw_df['user_id'].unique().tolist())
    user_map = {uid: f"User_{i+1}" for i, uid in enumerate(unique_user_ids)}
    raw_df['username'] = raw_df['user_id'].map(user_map)
    print(f"Anonymized {len(user_map)} users.")

    # ----------------------------------------------------
    # BIAS METRICS
    # ----------------------------------------------------
    print(("\n" + "="*40))
    print("CALCULATING DISPOSITION BIAS METRICS")
    print(("="*40))
    
    try:
        from bias_data_loader import BiasDataLoader
        from bias_metrics import calculate_bias_metrics
        from bias_reporting import generate_bias_report

        
        # Bias Loader Room IDs
        if not room_ids_filter:
            bias_room_ids = raw_df['room_id'].unique().tolist()
        else:
            bias_room_ids = room_ids_filter
            
        loader = BiasDataLoader(bias_room_ids)
        n_deals, n_ob = loader.load_data()
        
        if n_deals > 0:
            outcomes, unrealized = loader.reconstruct_outcomes()
            print(f"Calculating metrics...")
            bias_df, granular_df = calculate_bias_metrics(outcomes, unrealized)
            
            if not bias_df.empty:
                cols_to_use = [
                    'room_id', 'trader_id', 
                    'disposition_coef', 'holding_asymmetry', 
                    'entry_quality', 'regret_30s', 'regret_60s', 
                    'holding_time_vol_adj', 'mfe', 'mae',
                    'unrealized_pnl' 
                ]
                bias_subset = bias_df[cols_to_use]
                raw_df = raw_df.merge(bias_subset, on=['room_id', 'trader_id'], how='left')
                print(f"Merged bias metrics. Rows: {len(raw_df)}")
                
                # Generate Bias Report
                bias_report_dir = os.path.join(args.output_dir, "bias_reports")
                
                if 'username' in raw_df.columns:
                     if 'username' in bias_df.columns: bias_df.drop(columns=['username'], inplace=True)
                     user_map_df = raw_df[['room_id', 'trader_id', 'username']].drop_duplicates()
                     bias_df = bias_df.merge(user_map_df, on=['room_id', 'trader_id'], how='left')
                
                generate_bias_report(bias_df, bias_report_dir, granular_df)
                
                if not granular_df.empty:
                    plot_granular_distributions(granular_df, args.output_dir)

    except ImportError:
        print("Bias metrics modules not found.")
    except Exception as e:
        print(f"Error calculating bias metrics: {e}")
        import traceback
        traceback.print_exc()

    # Feature Engineering
    # Core psychological bias metrics (used as active clustering drivers)
    bias_features = [
        'disposition_coef', 
        'holding_asymmetry', 
        'entry_quality',
        'regret_30s',
        'regret_60s',
        'holding_time_vol_adj',
        'mfe',
        'mae'
    ]

    # Structural and operational metrics
    operational_features = [
        'pnl_percentage', 
        'client_deals_count',
        'position_abs_avg', 
        'position_reversal',
        'broken_position_count'
    ]

    feature_cols = bias_features + operational_features
    


    # Fill NAs
    if 'holding_asymmetry' in raw_df.columns:
        raw_df['holding_asymmetry'] = raw_df['holding_asymmetry'].fillna(1.0) # Neutral
    
    for c in feature_cols:
         if c not in raw_df.columns: raw_df[c] = 0
    raw_df[feature_cols] = raw_df[feature_cols].fillna(0) # Default 0
    
    def transform_features(df, skew_cols, pnl_cols):
        """Feature Transform (Log1p/SymLog + Scaling)"""
        df_transformed = df.copy()
        for c in skew_cols:
            if c in df_transformed.columns:
                df_transformed[c] = np.log1p(df_transformed[c])
        
        def symmetric_log(x):
            return np.sign(x) * np.log1p(np.abs(x))
            
        for c in pnl_cols:
            if c in df_transformed.columns:
                df_transformed[c] = symmetric_log(df_transformed[c])
        
        return df_transformed

    # Common transform params
    agg_skew_cols = ['broken_position_count', 'client_deals_count', 'position_abs_avg']
    agg_pnl_cols = ['pnl_percentage', 'lifetime_pnl']
    
    # Execution Logic based on Level
    if args.level == 'user':
        print("\n--- RUNNING USER LEVEL ANALYSIS ---")
        GLOBAL_OUTPUT_DIR = os.path.join(args.output_dir, "user_level")
        
        # User Aggregation
        session_df = transform_features(raw_df, agg_skew_cols, agg_pnl_cols)
        
        # Auto-pruning for session-level clustering features (biases only)
        session_clustering_features = bias_features.copy()
        corr_matrix = session_df[session_clustering_features].corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [column for column in upper.columns if any(upper[column] > 0.85)]
        session_clustering_features = [f for f in session_clustering_features if f not in to_drop]
        
        # Session level clustering params
        s_min_size = args.hdbscan_min_cluster_size if args.hdbscan_min_cluster_size is not None else 15
        s_min_samples = args.hdbscan_min_samples if args.hdbscan_min_samples is not None else 2
        temp_df, _ = run_clustering(
            session_df, 
            session_clustering_features, 
            min_cluster_size=s_min_size, 
            min_samples=s_min_samples, 
            cluster_selection_epsilon=args.hdbscan_epsilon,
            cluster_selection_method=args.hdbscan_selection_method,
            algorithm=args.clustering_algo, 
            k_range=(args.k_min, args.k_max)
        )
        raw_df['cluster_session'] = temp_df['cluster']
        
        consistency_scores = calculate_user_consistency_score(temp_df)
        df = aggregate_user_data(raw_df, feature_cols)
        
        if consistency_scores is not None:
             df = df.merge(consistency_scores, left_on='user_id', right_index=True, how='left')
             
        df['session_count'] = df['session_count'].fillna(1)
        df['persona_consistency'] = df['persona_consistency'].fillna(1)
        
        clustering_features = bias_features.copy()
        cluster_params = {
            'min_cluster_size': args.hdbscan_min_cluster_size if args.hdbscan_min_cluster_size is not None else 15,
            'min_samples': args.hdbscan_min_samples if args.hdbscan_min_samples is not None else 2,
            'cluster_selection_epsilon': args.hdbscan_epsilon,
            'cluster_selection_method': args.hdbscan_selection_method
        }
        
    else:
        print("\n--- RUNNING TRADER (SESSION) LEVEL ANALYSIS ---")
        df = raw_df
        GLOBAL_OUTPUT_DIR = args.output_dir
        clustering_features = bias_features.copy()
        cluster_params = {
            'min_cluster_size': args.hdbscan_min_cluster_size if args.hdbscan_min_cluster_size is not None else 25,
            'min_samples': args.hdbscan_min_samples if args.hdbscan_min_samples is not None else 3,
            'cluster_selection_epsilon': args.hdbscan_epsilon,
            'cluster_selection_method': args.hdbscan_selection_method
        }

    # Ensure output dirs exist
    os.makedirs(GLOBAL_OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(GLOBAL_OUTPUT_DIR, "personas"), exist_ok=True)
    os.makedirs(os.path.join(GLOBAL_OUTPUT_DIR, "plots"), exist_ok=True)

    # Explicitly convert to float to avoid Object/Decimal issues with numpy ufuncs
    for col in feature_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

    # Define weights 
    feature_weights = None

    # Transform for Final Clustering
    analysis_df = transform_features(df, agg_skew_cols, agg_pnl_cols)
    

    if np.isinf(analysis_df[feature_cols]).any().any():
        analysis_df[feature_cols] = analysis_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)

    # Auto-Pruning 
    print("Auto-Pruning Redundant Clustering Features...")
    corr_matrix = analysis_df[clustering_features].corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > 0.85)]
    print(f"   -> Dropping: {to_drop}")
    clustering_features = [f for f in clustering_features if f not in to_drop]

    # Clustering
    print("Running Clustering on Bias Features...")
    clustered_df, X_scaled = run_clustering(analysis_df, clustering_features, algorithm=args.clustering_algo, k_range=(args.k_min, args.k_max), feature_weights=feature_weights, **cluster_params)
    
    df['cluster'] = clustered_df['cluster']
    if 'umap_x' in clustered_df.columns:
        df['umap_x'] = clustered_df['umap_x']
        df['umap_y'] = clustered_df['umap_y']

    # Fallback if Hdbscan fails (Noise > 80%)
    if len(df[df['cluster'] == -1]) / len(df) > 0.8:
        print("High noise detected. Fallback to KMeans.")
        model, k = optimize_kmeans(X_scaled, k_range=(args.k_min, args.k_max))
        df['cluster'] = model.labels_

    # Save
    df.to_csv(os.path.join(GLOBAL_OUTPUT_DIR, "personas", f"{args.level}_personas.csv"), index=False)
    
    # Artifacts
    print("Generating artifacts...")
    cluster_profiles = df.groupby('cluster')[feature_cols].mean()
    cluster_profiles.to_csv(os.path.join(GLOBAL_OUTPUT_DIR, "personas", "cluster_profiles.csv"))
    
    plot_personas(df, GLOBAL_OUTPUT_DIR)
    
    # Explainability & Characterization
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    explain_clusters(df, feature_cols, X_scaled, GLOBAL_OUTPUT_DIR)
    audit_feature_quality(df, feature_cols, GLOBAL_OUTPUT_DIR)
    generate_persona_report(df, feature_cols, GLOBAL_OUTPUT_DIR)
    
    try:
        plot_3d_personas(df, X_scaled, GLOBAL_OUTPUT_DIR)
        # Pass clustering_features to SPLOM to keep it clean and focused on bias distributions
        generate_interactive_splom(df, clustering_features, GLOBAL_OUTPUT_DIR)
        generate_interactive_universe(df, GLOBAL_OUTPUT_DIR)
    except Exception as e:
        print(f"Visualization error: {e}")

    print("\nAnalysis Complete!")
    print(f"Check '{GLOBAL_OUTPUT_DIR}/personas/PERSONA_REPORT.md'")

if __name__ == "__main__":
    analyze_personas()
