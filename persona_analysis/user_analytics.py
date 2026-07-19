import pandas as pd
import numpy as np
from scipy import stats

def aggregate_user_data(trader_df, feature_cols):
    """
    Aggregates trader-level data into user-level profiles.
    Returns a dataframe where each row is a unique user.
    """
    print("Aggregating data to User Level...")
    
    if 'user_id' not in trader_df.columns:
        raise ValueError("Dataframe must contain 'user_id' for user analysis.")
        
    # 1. Aggregation (Mean/Std)
    agg_funcs = {col: ['mean', 'std'] for col in feature_cols}
    agg_funcs['room_id'] = 'count' # Quantity of sessions participation
    agg_funcs['pnl'] = 'sum'       # Cumulative Lifetime Profit and Loss (PnL)
    
    group_cols = ['user_id']
    if 'username' in trader_df.columns:
        group_cols.append('username')
        
    user_df = trader_df.groupby(group_cols).agg(agg_funcs)
    
    # Flatten MultiIndex
    user_df.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col for col in user_df.columns]
    
    # Rename aggregated columns to standardized nomenclature.
    user_df.rename(columns={'room_id_count': 'session_count', 'pnl_sum': 'lifetime_pnl'}, inplace=True)
    
    # Data Sanitation
    # Impute missing standard deviation values (NaN for single-session users) with zero.
    for col in feature_cols:
        user_df[f'{col}_std'] = user_df[f'{col}_std'].fillna(0)
        
    # Rename mean columns to original names for reuse.
    rename_map = {f'{col}_mean': col for col in feature_cols}
    user_df.rename(columns=rename_map, inplace=True)
    
    # Reintroduce user_id as a column from the index.
    user_df = user_df.reset_index()
    
    # 2. Derivation of User-Level Metrics
    # (Additional metric derivation logic can be implemented here if required)
    
    print(f"Aggregated {len(trader_df)} sessions into {len(user_df)} unique users.")
    return user_df

def calculate_user_consistency_score(trader_df):
    """
    Calculates a consistency score (0-1) for each user based on cluster stability.
    Returns a Series indexed by user_id.
    """
    if 'cluster' not in trader_df.columns:
        return None
        
    consistency = {}
    
    for user_id, group in trader_df.groupby('user_id'):
        if len(group) < 2:
            consistency[user_id] = 1.0 # default for single session
            continue
            
        # Calculate dominance of the primary persona/cluster.
        counts = group['cluster'].value_counts()
        # Exclude noise points (-1)
        if -1 in counts and len(counts) > 1:
             counts = counts.drop(-1)
             
        if counts.empty:
             score = 0.0
        else:
             score = counts.iloc[0] / len(group)
             
        consistency[user_id] = score
        
    return pd.Series(consistency, name='persona_consistency')
