import os
import pandas as pd
import numpy as np
import xgboost as xgb
import shap
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
import matplotlib.pyplot as plt

def explain_clusters(df, feature_cols, X_scaled, output_dir):
    """
    Uses XGBoost and SHAP to explain the clusters.
    """
    print("Running Cluster Explanation (XGBoost + SHAP)...")
    
    # Supervised Classification
    mask = df['cluster'] != -1
    if not mask.any():
        print("Only noise found. Skipping explanation.")
        return
        
    # Use raw features for interpretability
    X_raw = df.loc[mask, feature_cols]
    
    X_train = X_raw
    y_train = df.loc[mask, 'cluster']
    unique_classes = np.sort(y_train.unique())
    class_mapping = {original: mapped for mapped, original in enumerate(unique_classes)}
    y_train_mapped = y_train.map(class_mapping)
    
    # Train XGBoost
    try:
        model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', device="cuda", tree_method="hist")
        model.fit(X_train, y_train_mapped)
        print("   -> XGBoost trained on GPU.")
    except Exception:
        print("   -> GPU failed or not found. Training on CPU (n_jobs=-1)...")
        model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', n_jobs=-1)
        model.fit(X_train, y_train_mapped)
    
    # Feature Importance
    importance = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    imp_path = os.path.join(output_dir, "personas", "feature_importance_xgb.csv")
    importance.to_csv(imp_path, index=False)
    print(f"Feature Importance saved to {imp_path}")
    
    # SHAP Contributions
    try:
        # Sample data for SHAP if it's too large
        shap_sample = X_train
        if len(X_train) > 500:
            print(f"   -> Sampling 500 points for SHAP explanation (total: {len(X_train)})...")
            rng = np.random.RandomState(42)
            indices = rng.choice(X_train.shape[0], 500, replace=False)
            shap_sample = X_train.iloc[indices]
            
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(shap_sample)
        
        n_classes = len(np.unique(y_train))
        
        # SHAP Summary Plot
        plt.figure(figsize=(10, 8))
        
        if n_classes > 10:
             print(f"Too many classes ({n_classes}) for detailed SHAP summary. Using top 5 classes or aggregate.")
             shap.summary_plot(shap_values, shap_sample, feature_names=feature_cols, plot_type="bar", show=False)
        else:
             shap.summary_plot(shap_values, shap_sample, feature_names=feature_cols, show=False)
             
        plt.title("SHAP Feature Impact on Clusters")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "plots", "shap_summary.png"))
        plt.close()
        print("SHAP Summary plot saved.")
    except Exception as e:
        print(f"SHAP explanation failed: {e}")

    # Surrogate Decision Tree
    print("Generating Decision Tree Rules...")
    tree = DecisionTreeClassifier(max_depth=3, random_state=42)
    tree.fit(X_train, y_train)
    
    rules = export_text(tree, feature_names=feature_cols)
    rules_path = os.path.join(output_dir, "personas", "decision_rules.txt")
    with open(rules_path, "w") as f:
        f.write(rules)
    print(f"Decision Rules saved to {rules_path}")
    
    # Plot Tree
    plt.figure(figsize=(20, 10))
    plot_tree(tree, feature_names=feature_cols, filled=True, rounded=True, class_names=[str(c) for c in np.unique(y_train)])
    plt.title("Decision Tree Approximation (Max Depth 3)")
    plt.savefig(os.path.join(output_dir, "plots", "decision_tree.png"))
    plt.close()

def audit_feature_quality(df, feature_cols, output_dir):
    """
    Audits feature selection quality by identifying low-variance or negligible-importance features.
    """
    print("Auditing Feature Quality...")
    
    # 1. Variance Analysis
    variances = df[feature_cols].var()
    low_var = variances[variances < 1e-6]
    
    audit_path = os.path.join(output_dir, "personas", "feature_audit.txt")
    with open(audit_path, "w") as f:
        f.write("FEATURE QUALITY AUDIT\n")
        f.write("=====================\n\n")
        
        if not low_var.empty:
            f.write("LOW VARIANCE FEATURES (Consider Removing):\n")
            for feat, var in low_var.items():
                f.write(f"- {feat}: {var:.6f}\n")
        else:
            f.write("No low variance features found.\n")
            
        f.write("\nFEATURE IMPORTANCE (from XGBoost):\n")
        imp_path = os.path.join(output_dir, "personas", "feature_importance_xgb.csv")
        if os.path.exists(imp_path):
            imp_df = pd.read_csv(imp_path)
            for _, row in imp_df.iterrows():
                f.write(f"- {row['Feature']}: {row['Importance']:.6f}\n")
                
            # Flag unimportant
            unimportant = imp_df[imp_df['Importance'] < 0.01]['Feature'].tolist()
            if unimportant:
                f.write(f"\nUNIMPORTANT FEATURES (< 1% impact): {', '.join(unimportant)}\n")
                print(f"Suggestion: Remove the following features: {unimportant}")
