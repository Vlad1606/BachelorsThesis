
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import pandas as pd
from sklearn.preprocessing import RobustScaler, QuantileTransformer
import numpy as np
from joblib import Parallel, delayed

def _fit_and_score(k, X):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    score = silhouette_score(X, labels)
    return k, score, kmeans

def optimize_kmeans(X, k_range=(2, 10), n_jobs=-1):
    """
    Finds optimal K using Silhouette Score in parallel.
    """
    print(f"   -> Finding optimal K (range {k_range}) with n_jobs={n_jobs}...")
    
    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_and_score)(k, X) for k in range(k_range[0], k_range[1] + 1)
    )
    
    # Selection of Optimal K
    # Identify the cluster count maximizing the Silhouette Coefficient.
    best_k, best_score, best_model = max(results, key=lambda x: x[1])
            
    print(f"   -> Optimal K found: {best_k} (Silhouette: {best_score:.4f})")
    return best_model, best_k

def run_clustering(df, feature_cols, min_cluster_size=35, min_samples=5, cluster_selection_epsilon=0.0, cluster_selection_method='eom', algorithm='hdbscan', k_range=(3, 10), feature_weights=None):
    """
    Performs scaling, clustering (HDBSCAN or KMeans), and UMAP projection.
    """
    print("Normalizing data...")
    import hdbscan
    import umap
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        print(f"Warning: Missing columns in dataframe: {missing_cols}")
        for c in missing_cols:
            df[c] = 0
            
    df[feature_cols] = df[feature_cols].fillna(0)
    
    # Quantile Normalize (Gaussian)
    scaler = QuantileTransformer(output_distribution='normal', random_state=42, n_quantiles=min(len(df), 1000))
    X_scaled = scaler.fit_transform(df[feature_cols])
    
    # Apply post-normalization weights to prioritize specific dimensions (e.g. biases) in distance calculations
    if feature_weights:
        print("Applying post-normalization weights...")
        for idx, col in enumerate(feature_cols):
            if col in feature_weights:
                X_scaled[:, idx] *= feature_weights[col]
    
    if algorithm == 'kmeans':
        print("Running Optimized KMeans...")
        model, k = optimize_kmeans(X_scaled, k_range=k_range)
        df['cluster'] = model.labels_
    else:
        # Density-Based Clustering (HDBSCAN)
        print(f"Running HDBSCAN clustering (min_cluster_size={min_cluster_size}, min_samples={min_samples}, epsilon={cluster_selection_epsilon}, method={cluster_selection_method})...")
        try:
            # Configure HDBSCAN
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=min_cluster_size, 
                min_samples=min_samples, 
                cluster_selection_epsilon=cluster_selection_epsilon,
                cluster_selection_method=cluster_selection_method,
                gen_min_span_tree=True
            )
            labels = clusterer.fit_predict(X_scaled)
            df['cluster'] = labels
            
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            print(f"Found {n_clusters} clusters (plus noise).")
        except Exception as e:
            print(f"HDBSCAN failed: {e}. Falling back to Scaled KMeans.")
            model, k = optimize_kmeans(X_scaled, k_range=k_range)
            df['cluster'] = model.labels_
            print(f"Used KMeans (k={k}) due to HDBSCAN error.")

    # UMAP Projection (2D)
    print("Running UMAP projection (n_jobs=-1)...")
    try:
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42, n_jobs=-1)
        embedding = reducer.fit_transform(X_scaled)
        df['umap_x'] = embedding[:, 0]
        df['umap_y'] = embedding[:, 1]
    except Exception as e:
        print(f"UMAP failed: {e}. Using PCA instead.")
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2)
        embedding = pca.fit_transform(X_scaled)
        df['umap_x'] = embedding[:, 0]
        df['umap_y'] = embedding[:, 1]
        
    return df, X_scaled
