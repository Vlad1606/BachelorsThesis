import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_consistency(df, output_dir):
    """
    Analyzes consistency of personas for users across multiple rooms.
    """
    print("Analyzing consistency...")
    if 'user_id' not in df.columns:
        print("Warning: user_id not in dataframe. Skipping consistency analysis.")
        return

    # Find users with >1 session
    user_counts = df['user_id'].value_counts()
    multi_session_users = user_counts[user_counts >= 2].index
    
    if len(multi_session_users) == 0:
        print("No users with multiple sessions found. Skipping consistency.")
        return

    print(f"Found {len(multi_session_users)} users with multiple sessions.")
    
    subset = df[df['user_id'].isin(multi_session_users)]
    
    consistency_data = []
    
    for user in multi_session_users:
        user_runs = subset[subset['user_id'] == user]
        clusters = user_runs['cluster'].tolist()
        
        # Ignore noise (-1)
        valid_clusters = [c for c in clusters if c != -1]
        if not valid_clusters: valid_clusters = clusters
            
        counts = pd.Series(valid_clusters).value_counts()
        dominant = counts.index[0]
        score = counts.iloc[0] / len(clusters)
        
        consistency_data.append({
            'user_id': user,
            'total_sessions': len(clusters),
            'dominant_cluster': dominant,
            'consistency_score': score,
            'clusters': str(clusters)
        })
        
    const_df = pd.DataFrame(consistency_data)
    
    output_path = os.path.join(output_dir, "personas", "consistency_report.csv")
    const_df.to_csv(output_path, index=False)
    print(f"Consistency report saved to {output_path}")
    
    # Plot consistency distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(const_df['consistency_score'], bins=10, kde=True, color='purple')
    plt.axvline(const_df['consistency_score'].mean(), color='red', linestyle='--', label=f'Avg: {const_df["consistency_score"].mean():.2%}')
    plt.title("Trader Consistency Distribution (Multi-Session Users)")
    plt.xlabel("Consistency Score")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, "plots", "consistency_dist.png"))
    plt.close()

def audit_feature_quality(df, feature_cols, output_dir):
    """
    Checks for low variance and prints weak features based on XGBoost importance.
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
                
            # Identify negligible features (< 1%)
            unimportant = imp_df[imp_df['Importance'] < 0.01]['Feature'].tolist()
            if unimportant:
                f.write(f"\nUNIMPORTANT FEATURES (< 1% impact): {', '.join(unimportant)}\n")
                print(f"Suggestion: Remove the following features: {unimportant}")

def generate_persona_report(df, feature_cols, output_dir):
    """
    Generates a human-readable report describing the personas.
    """
    print("Generating Persona Scorecards...")
    
    profiles = df.groupby('cluster')[feature_cols].mean()
    global_mean = df[feature_cols].mean()
    global_std = df[feature_cols].std()
    
    report_path = os.path.join(output_dir, "personas", "PERSONA_REPORT.md")
    
    with open(report_path, "w") as f:
        f.write("# Trader Persona Report\n\n")
        f.write(f"Analysis of {len(df)} traders across {len(profiles)} personas.\n\n")
        
        for cluster_id in profiles.index:
            if cluster_id == -1:
                title = "Persona -1: NOISE / OUTLIERS"
            else:
                title = f"Persona {cluster_id}"
            
            f.write(f"## {title}\n")
            
            # Calculate population prevalence.
            count = len(df[df['cluster'] == cluster_id])
            pct = count / len(df) * 100
            f.write(f"**Population:** {count} traders ({pct:.1f}%)\n\n")
            
            f.write("### Key Characteristics:\n")
            
            matches = []
            
            # Comparative Analysis (Z-score)
            row = profiles.loc[cluster_id]
            for col in feature_cols:
                mean = global_mean[col]
                std = global_std[col]
                if std == 0: continue
                
                z_score = (row[col] - mean) / std
                
                # Qualitative descriptors
                if z_score > 1.5:
                    desc = "Very High"
                elif z_score > 0.5:
                    desc = "High"
                elif z_score < -1.5:
                    desc = "Very Low"
                elif z_score < -0.5:
                    desc = "Low"
                else:
                    continue # Average
                    
                matches.append((col, desc, z_score))
            
            # Rank by significance
            matches.sort(key=lambda x: abs(x[2]), reverse=True)
            
            if matches:
                for col, desc, z in matches:
                    readable_col = col.replace('_', ' ').title()
                    f.write(f"- **{desc} {readable_col}** (Z={z:.2f})\n")
            else:
                f.write("- Average across all metrics.\n")
                
            f.write("\n")
            
    print(f"Report saved to {report_path}")
