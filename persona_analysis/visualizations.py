import os
import pandas as pd
import numpy as np
import umap
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D

def plot_personas(df, output_dir):
    plt.figure(figsize=(12, 10))
    
    # Isolate noise (label -1) from clusters
    curr_df = df.copy()
    if 'cluster' not in curr_df.columns:
        curr_df['cluster'] = 0

    noise = curr_df[curr_df['cluster'] == -1]
    clustered = curr_df[curr_df['cluster'] != -1]
    
    # Plot noise (background)
    if not noise.empty:
        plt.scatter(noise['umap_x'], noise['umap_y'], c='lightgrey', label='Noise', alpha=0.5, s=20)
    
    # Plot clusters (colored)
    if not clustered.empty:
        scatter = plt.scatter(clustered['umap_x'], clustered['umap_y'], 
                              c=clustered['cluster'], cmap='viridis', s=50, alpha=0.8, edgecolors='w')
        plt.colorbar(scatter, label='Cluster ID')
    
    plt.title('Trader Personas (UMAP Projection)', fontsize=16)
    plt.xlabel('Dimension 1')
    plt.ylabel('Dimension 2')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.3)
    
    output_path = os.path.join(output_dir, "plots", "personas_umap.png")
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Plot saved to {output_path}")

def plot_3d_personas(df, X_scaled, output_dir):
    print("Generating 3D UMAP projection (n_jobs=-1)...")
    try:
        reducer_3d = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=3, random_state=42, n_jobs=-1)
        embedding_3d = reducer_3d.fit_transform(X_scaled)
        
        df['umap_3d_x'] = embedding_3d[:, 0]
        df['umap_3d_y'] = embedding_3d[:, 1]
        df['umap_3d_z'] = embedding_3d[:, 2]
        
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        clustered = df[df['cluster'] != -1]
        noise = df[df['cluster'] == -1]
        
        # Visualize noise points in 3D space.
        ax.scatter(noise['umap_3d_x'], noise['umap_3d_y'], noise['umap_3d_z'], c='lightgrey', alpha=0.3, s=20, label='Noise')
        
        # Visualize clusters in 3D space.
        if not clustered.empty:
            scatter = ax.scatter(clustered['umap_3d_x'], clustered['umap_3d_y'], clustered['umap_3d_z'], 
                               c=clustered['cluster'], cmap='viridis', s=50, alpha=0.8, edgecolors='w')
            plt.colorbar(scatter, label='Cluster ID')
            
        ax.set_title('Trader Personas (3D UMAP)', fontsize=16)
        output_path = os.path.join(output_dir, "plots", "personas_3d.png")
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"3D Plot saved to {output_path}")
        
    except Exception as e:
        print(f"3D UMAP failed: {e}")

def generate_interactive_universe(df, output_dir):
    """
    Creates a standalone HTML file with a rotatable, zoomable 3D scatter plot.
    """
    print("Generating Interactive 3D HTML...")
    if 'umap_3d_x' not in df.columns:
        print("Missing 3D coordinates. Skipping interactive plot.")
        return

    plot_df = df.copy()
    plot_df['Persona'] = plot_df['cluster'].apply(lambda x: f"Persona {x}" if x >= 0 else "Noise")
    
    # Define hover tooltips
    hover_cols = []
    # Add features
    for col in plot_df.columns:
        if col in ['pnl_percentage', 'total_volume', 'online_time', 'return_on_volume']:
            hover_cols.append(col)
            
    if 'username' in plot_df.columns:
        id_col = 'username'
    else:
        id_col = 'trader_id' if 'trader_id' in plot_df.columns else 'user_id'
    
    fig = px.scatter_3d(
        plot_df,
        x='umap_3d_x',
        y='umap_3d_y',
        z='umap_3d_z',
        color='Persona',
        hover_name=id_col,
        hover_data=hover_cols,
        title='Interactive Trader Universe (3D Manifold)',
        opacity=0.8,
        size_max=10
    )
    
    fig.update_traces(marker=dict(size=4, line=dict(width=0.5, color='DarkSlateGrey')))
    fig.update_layout(scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='Z'))
    
    out_path = os.path.join(output_dir, "interactive_universe.html")
    fig.write_html(out_path)
    print(f"Interactive plot saved to {out_path}")

def generate_interactive_splom(df, feature_cols, output_dir):
    """
    Generates an interactive Scatter Plot Matrix (SPLOM) of the top features.
    """
    print("Generating Interactive Feature Grid (SPLOM)...")
    
    # 1. Feature Importance
    imp_path = os.path.join(output_dir, "personas", "feature_importance_xgb.csv")
    if not os.path.exists(imp_path):
        print("   -> Feature importance file missing.")
        sorted_features = feature_cols
    else:
        imp_df = pd.read_csv(imp_path)
        sorted_features = imp_df['Feature'].tolist()
        
    # 2. Variable Selection (Remove Redundant)
    selected_features = []
    correlation_matrix = df[feature_cols].corr().abs()
    
    for feature in sorted_features:
        if len(selected_features) >= 5: # Top 5 only
            break
            
        is_correlated = False
        for selected in selected_features:
            corr = correlation_matrix.loc[feature, selected]
            if corr > 0.7:
                print(f"   -> Skipping {feature} (High correlation {corr:.2f} with {selected})")
                is_correlated = True
                break
        
        if not is_correlated:
            selected_features.append(feature)
            
    print(f"   -> Selected Dimensions: {selected_features}")
    
    # 3. Generate Visualization
    plot_df = df.copy()
    plot_df['Persona'] = plot_df['cluster'].apply(lambda x: f"Persona {x}" if x >= 0 else "Noise")
    
    # Format column names for readability.
    readable_map = {f: f.replace('_', ' ').title() for f in selected_features}
    plot_df.rename(columns=readable_map, inplace=True)
    readable_dims = list(readable_map.values())
    
    # Determine Label column (Username > ID)
    if 'username' in plot_df.columns:
        id_col = 'username'
    else:
        id_col = 'trader_id' if 'trader_id' in plot_df.columns else 'user_id'
    
    fig = px.scatter_matrix(
        plot_df,
        dimensions=readable_dims,
        color="Persona",
        title="Interactive Feature Interactions (Top Drivers, Decorrelated)",
        hover_name=id_col,
        opacity=0.7,
        height=1000,
        width=1000
    )
    
    fig.update_traces(diagonal_visible=False) 
    
    out_path = os.path.join(output_dir, "interactive_feature_grid.html")
    fig.write_html(out_path)
    print(f"Interactive Grid saved to {out_path}")

def plot_granular_distributions(granular_df, output_dir):
    """
    Generates distribution plots for deal-level metrics (Entry Quality, Regret) per user.
    """
    print("Generating Granular Distribution Plots...")
    
    # Ensure directory exists
    plot_dir = os.path.join(output_dir, "plots", "distributions")
    os.makedirs(plot_dir, exist_ok=True)
    
    # 1. Data Prep
    cols = ['username', 'entry_quality_score', 'regret_30s', 'regret_60s', 'exit_pnl']
    if 'username' not in granular_df.columns:
        if 'user_id' in granular_df.columns:
             granular_df['username'] = granular_df['user_id'].astype(str)
        else:
             print("Warning: No username/user_id in granular data. Skipping plots.")
             return

    # Filter low-volume users
    user_counts = granular_df['username'].value_counts()
    active_users = user_counts[user_counts > 10].index
    
    if len(active_users) > 20:
        print(f"   -> Too many users ({len(active_users)}). Plotting top 20 by volume.")
        active_users = active_users[:20]
        
    plot_df = granular_df[granular_df['username'].isin(active_users)].copy()
    
    if plot_df.empty:
        print("   -> No data left after filtering. Skipping.")
        return

    # Outlier Mitigation (Quantile)
    def filter_outliers(df, col, lower_q=0.01, upper_q=0.99):
        if col not in df.columns: return df
        low = df[col].quantile(lower_q)
        high = df[col].quantile(upper_q)
        return df[(df[col] >= low) & (df[col] <= high)]

    # 1. Sanitize Entry Quality Data
    print("   -> Filtering outliers for Entry Quality Plots...")
    eq_df = filter_outliers(plot_df, 'entry_quality_score')

    # 2. Generate Boxplots (Entry Quality)
    plt.figure(figsize=(14, 8))
    sns.boxplot(data=eq_df, x='username', y='entry_quality_score', palette='coolwarm')
    plt.title('Distribution of Entry Quality per User (Granular Deals, 1-99% trimmed)')
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "entry_quality_dist.png"))
    plt.close()
    
    # 3. Generate Boxplots (Regret @ 30s)
    if 'regret_30s' in plot_df.columns:
        print("   -> Filtering outliers for Regret Plots...")
        reg_df = filter_outliers(plot_df, 'regret_30s')
        
        plt.figure(figsize=(14, 8))
        sns.boxplot(data=reg_df, x='username', y='regret_30s', palette='magma')
        plt.title('Distribution of Regret (30s) per User (1-99% trimmed)')
        plt.xticks(rotation=45, ha='right')
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "regret_30s_dist.png"))
        plt.close()

    # 4. Scatter Plot: Entry Quality vs Realized PnL
    # Apply filtering to PnL data.
    if 'exit_pnl' in plot_df.columns:
        print("   -> Filtering outliers for PnL Scatter...")
        univ_df = filter_outliers(plot_df, 'exit_pnl', 0.01, 0.99)
        univ_df = filter_outliers(univ_df, 'entry_quality_score', 0.005, 0.995) # Slightly wider
        
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=univ_df, x='entry_quality_score', y='exit_pnl', hue='username', alpha=0.5, s=15, legend='brief')
        plt.title('Deal Universe: Entry Quality vs Realized PnL (Trimmed)')
        plt.axhline(0, color='grey', linestyle='--')
        plt.axvline(0, color='grey', linestyle='--')
        
        if len(active_users) > 10:
            plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
            
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "deal_universe_pnl.png"))
        plt.close()
    
    # 5. MFE vs MAE Scatter (Path Dependency Analysis)
    if 'mfe' in plot_df.columns and 'mae' in plot_df.columns:
        print("   -> Filtering outliers for MFE/MAE Scatter...")
        plt.figure(figsize=(10, 8))
        # Filter out trivial cases (zero values)
        mm_df = plot_df[(plot_df['mfe'] != 0) | (plot_df['mae'] != 0)].copy()
        
        # Filter Outliers using 99th percentile cutoff
        mm_df = filter_outliers(mm_df, 'mfe', 0, 0.99)
        mm_df = filter_outliers(mm_df, 'mae', 0, 0.99) 
        
        # Prepare PnL Coloring based on ROI
        # compute Percentage PnL (ROI) per deal if possible
        color_col = None
        color_label = 'Realized PnL'
        
        if 'exit_pnl' in mm_df.columns:
            # ROI = PnL / Notional. Normalize to reduce size bias.
            price_col = 'pos_avg_price' if 'pos_avg_price' in mm_df.columns else ('entry_price' if 'entry_price' in mm_df.columns else ('price_open' if 'price_open' in mm_df.columns else None))
            
            size_col = 'amount' if 'amount' in mm_df.columns else ('size' if 'size' in mm_df.columns else ('volume' if 'volume' in mm_df.columns else 'qty'))
            
            # Verify required columns exist for ROI calculation.
            if price_col and size_col in mm_df.columns and price_col is not None and size_col is not None:
       
                # Compute ROI: PnL / Notional.
                notional = mm_df[price_col] * mm_df[size_col]
                # Avoid division by zero
                mm_df['pnl_percent'] = np.where(notional > 0, (mm_df['exit_pnl'] / notional) * 100, 0)
                
                # Sanitize infinite values
                mm_df['pnl_percent'] = mm_df['pnl_percent'].replace([np.inf, -np.inf], 0).fillna(0)

                # Use ROI
                target_metric = mm_df['pnl_percent']
                color_label = 'Realized ROI (%)'
            else:
                # Fallback to simple price return if size is missing
                print(f"   -> Missing columns for ROI calc (Available: {mm_df.columns.tolist()}). Using Raw PnL.")
                target_metric = mm_df['exit_pnl']
                color_label = 'Realized PnL ($)'

            # Clip values to [1st, 99th] percentile for robust color scaling.
            p_low = target_metric.quantile(0.01)
            p_high = target_metric.quantile(0.99)
            mm_df['color_metric_clipped'] = target_metric.clip(lower=p_low, upper=p_high)
            color_col = 'color_metric_clipped'
            
            # Sort by metric to ensure high-value points are rendered on top (z-order).
            mm_df = mm_df.sort_values(by=color_col, ascending=True)

            # Center Colormap at 0 (Anchor to 99th percentile)
            
            if p_high > 0:
                v_max = abs(p_high)
            else:
                # Use symmetric max if scale is entirely negative
                v_max = max(abs(p_low), abs(p_high))
            
            # Handle edge case where max value is zero.
            if v_max == 0: v_max = 1.0 
            
            norm_range = (-v_max, v_max)
            print(f"   -> Color Scale Range: {norm_range} (Centered at 0, anchored to p99)")

            # Scatter with PnL Gradient
            sns.scatterplot(
                data=mm_df, 
                x='mae', 
                y='mfe', 
                hue=color_col, 
                hue_norm=norm_range,
                palette='RdYlGn', 
                alpha=0.6, 
                s=20,
                legend='brief' 
            )
            # Re-label legend
            plt.legend(title=color_label, bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
            
        else:
            # Fallback to username if PnL missing
            sns.scatterplot(data=mm_df, x='mae', y='mfe', hue='username', alpha=0.6, s=20)
            if len(active_users) > 10:
                plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
        
        # Add 1:1 Reference Line (Risk = Reward parity)
        if not mm_df.empty:
            max_val = max(mm_df['mfe'].max(), mm_df['mae'].max())
            plt.plot([0, max_val], [0, max_val], 'k--', alpha=0.5, label='1:1 Risk/Reward')
        
        plt.title(f'MFE vs MAE (Trimmed top 1%) - Colored by {color_label}')
        plt.xlabel('MAE (Max Drawdown during trade)')
        plt.ylabel('MFE (Max Profit available during trade)')
        
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "mfe_mae_scatter_global.png"))
        plt.close()
        
    # 6. Volatility Adjusted Holding Time Distribution
    if 'holding_time_vol_adj' in plot_df.columns:
        print("   -> Filtering outliers for Vol Adj Holding Time...")
        plt.figure(figsize=(10, 6))
        
        # Apply IQR filtering to remove extreme outliers
        h_df = plot_df.copy()
        q1 = h_df['holding_time_vol_adj'].quantile(0.25)
        q3 = h_df['holding_time_vol_adj'].quantile(0.75)
        iqr = q3 - q1
        upper_bound = q3 + 1.5 * iqr
        
        # Apply filtering
        h_df = h_df[h_df['holding_time_vol_adj'] <= upper_bound]
        
        sns.histplot(data=h_df, x='holding_time_vol_adj', hue='username', element="step", multiple="layer", alpha=0.3)
        plt.title(f'Volatility Adjusted Holding Time (IQR Cleaned, Max={upper_bound:.2f})')
        plt.xlabel('Risk Units Endured (Time * Volatility)')
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "holding_time_vol_adj_dist.png"))
        plt.close()
        
        # 6b. Scatter Plot: Risk Units vs Realized PnL
        print("   -> Generating Risk vs PnL Gradient Plot...")
        plt.figure(figsize=(10, 8))
        
        # Reuse filtered data 'h_df'
        if 'exit_pnl' in h_df.columns:
            # Exclude extreme PnL outliers to optimize color scale resolution
            p_low = h_df['exit_pnl'].quantile(0.01)
            p_high = h_df['exit_pnl'].quantile(0.99)
            g_df = h_df[(h_df['exit_pnl'] >= p_low) & (h_df['exit_pnl'] <= p_high)].copy()
            
            # Scatter with c=PnL
            norm = plt.Normalize(g_df['exit_pnl'].min(), g_df['exit_pnl'].max())
            points = plt.scatter(
                g_df['holding_time_vol_adj'], 
                g_df['exit_pnl'], 
                c=g_df['exit_pnl'], 
                cmap='RdYlGn', 
                alpha=0.6, 
                s=20,
                edgecolors='none' # Optimize rendering performance
            )
            
            # Add Breakeven Line
            plt.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
            
            cbar = plt.colorbar(points, label='Realized PnL')
            plt.title('Risk Units Endured vs PnL (Gradient)')
            plt.xlabel('Risk Units (Time * Volatility)')
            plt.ylabel('Realized PnL')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(plot_dir, "holding_time_vol_adj_gradient.png"))
            plt.close()

        
def plot_single_user_granular(user_deals_df, output_dir):
    plot_dir = os.path.join(output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    
    if user_deals_df.empty:
        return

    # Helper for histograms
    def simple_hist(data, col_name, title, filename, color):
        plt.figure(figsize=(8, 5))
        valid = data.replace([np.inf, -np.inf], np.nan).dropna() # Remove non-finite values
        
        if len(valid) == 0:
            plt.figtext(0.5, 0.5, "No Data Available (NaN/Inf filtered)", ha='center')
            plt.tight_layout()
            plt.savefig(os.path.join(plot_dir, filename))
            plt.close()
            return

        if len(valid) < 5:
            # Strip plot if very few
            sns.stripplot(x=valid, color=color, size=8, jitter=True)
        else:
            sns.histplot(valid, kde=True, color=color, bins=min(len(valid)//2, 30))
            
        plt.axvline(valid.mean(), color='orange', linestyle='--', label=f"Mean: {valid.mean():.2f}")
        plt.title(title)
        plt.xlabel(col_name)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, filename))
        plt.close()

    # 1. Entry Quality
    if 'entry_quality_score' in user_deals_df.columns:
        simple_hist(user_deals_df['entry_quality_score'], 'Entry Quality (Pips)', 
                   'Distribution of Entry Quality (All Deals)', 'granular_entry_quality.png', 'green')
                   
    # 2. Regret
    if 'regret_30s' in user_deals_df.columns:
        simple_hist(user_deals_df['regret_30s'], 'Regret 30s', 
                   'Distribution of Regret 30s (All Exits)', 'granular_regret_30s.png', 'purple')
                   
    # 3. MFE vs MAE (Single User)
    if 'mfe' in user_deals_df.columns and 'mae' in user_deals_df.columns:
        mm_df = user_deals_df[(user_deals_df['mfe'].notna()) & (user_deals_df['mae'].notna())]
        if not mm_df.empty:
            plt.figure(figsize=(8, 8))
            points = plt.scatter(mm_df['mae'], mm_df['mfe'], c=mm_df['exit_pnl'] > 0, cmap='RdYlGn', alpha=0.6)
            
            max_v = max(mm_df['mfe'].max(), mm_df['mae'].max())
            plt.plot([0, max_v], [0, max_v], 'k--', alpha=0.5, label='1:1')
            
            plt.title('MFE vs MAE (Green=Win, Red=Loss)')
            plt.xlabel('MAE (Max Pain)')
            plt.ylabel('MFE (Max Gain Potential)')
            plt.tight_layout()
            plt.savefig(os.path.join(plot_dir, "granular_mfe_mae.png"))
            plt.close()
            
    # 4. Holding Asymmetry
    hold_col = 'holding_time_vol_adj' if 'holding_time_vol_adj' in user_deals_df.columns else 'holding_time'
    label = "Vol Adj Holding Time" if hold_col == 'holding_time_vol_adj' else "Holding Time (s)"
    
    if hold_col in user_deals_df.columns and 'exit_pnl' in user_deals_df.columns:
        # Categorize outcomes
        user_deals_df = user_deals_df.copy()
        user_deals_df['Outcome'] = user_deals_df['exit_pnl'].apply(lambda x: 'Winner' if x > 0 else 'Loser')
        
        plt.figure(figsize=(8, 6))
        # Filter extreme high values (top 5%)
        h_data = user_deals_df[user_deals_df[hold_col] < user_deals_df[hold_col].quantile(0.95)]
        
        if not h_data.empty:
            sns.boxplot(data=h_data, x='Outcome', y=hold_col, palette={'Winner': 'green', 'Loser': 'red'})
            plt.title(f'Holding Time Asymmetry ({label})')
            plt.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(plot_dir, "granular_holding_asymmetry.png"))
            plt.close()
