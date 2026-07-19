import pandas as pd
import numpy as np
import scipy.stats
import warnings

def calculate_bias_metrics(outcomes_df, unrealized_pnl_df):
    """
    Aggregates trade outcomes and Unrealized PnL to compute bias metrics per trader.
    Vectorized implementation using groupby.
    
    Returns:
        tuple: (aggregated_df, granular_df)
    """
    if outcomes_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    print(f"Calculating metrics for {outcomes_df['trader_id'].nunique()} traders (Vectorized)...")
    
    # 1. Row Metrics
    df = outcomes_df.copy()
    
    df['is_realized_gain'] = (df['is_exit'] & (df['exit_pnl'] > 0)).astype(int)
    df['is_realized_loss'] = (df['is_exit'] & (df['exit_pnl'] < 0)).astype(int)
    
    # Inventory Valuation
    df['unrealized_gain'] = (df['inventory_pnl'] > 0).astype(int)
    df['unrealized_loss'] = (df['inventory_pnl'] < 0).astype(int)
    
    # Holding Duration (Win/Loss)
    df['win_hold'] = df['holding_time'].where(df['is_realized_gain'] == 1)
    df['loss_hold'] = df['holding_time'].where(df['is_realized_loss'] == 1)
    
    # Regret Calculation (Counterfactual)
    
    for win in ['30s', '60s', '300s']:
        col = f'fwd_{win}'
        if col in df.columns:
            regret_val = np.where(
                df['side'] == 'sell',
                (df[col] - df['price']) / df['price'] * 10000,
                (df['price'] - df[col]) / df['price'] * 10000
            )
            regret_val = np.where(df['is_exit'], regret_val, np.nan)
            df[f'regret_{win}'] = regret_val

    # Entry Quality (Market Timing T+5s)
    if 'fwd_5s' in df.columns:
        qual_val = np.where(
            df['side'] == 'buy',
            (df['fwd_5s'] - df['price']) / df['price'] * 10000,
            (df['price'] - df['fwd_5s']) / df['price'] * 10000
        )
        # Entry Quality applies to ENTRIES (Opening).
        qual_val = np.where(~df['is_exit'], qual_val, np.nan)
        df['entry_quality_score'] = qual_val
    
    # 2. GroupBy Aggregation

    # Dictionary of aggregations
    aggs = {
        'deal_id': 'count', 
        'exit_pnl': 'sum', 
        'is_realized_gain': 'sum',
        'is_realized_loss': 'sum',
        'win_hold': 'mean',
        'win_hold': 'mean',
        'loss_hold': 'mean',
        'unrealized_gain': 'sum',
        'unrealized_loss': 'sum',
        'user_id': 'first', 
    }
    
    for c in df.columns:
        if c.startswith('regret_') or c in ['entry_quality_score', 'holding_time_vol_adj', 'mfe', 'mae']:
            aggs[c] = 'mean'
            
    grouped = df.groupby(['room_id', 'trader_id']).agg(aggs)
    
    # Rename columns for clarity
    grouped = grouped.rename(columns={
        'deal_id': 'n_trades',
        'exit_pnl': 'realized_pnl',
        'entry_quality_score': 'entry_quality'
    })
    
    # 3. Merge Unrealized PnL & Calculate Final Metrics
    
    # Unrealized PnL
    unrealized_metrics = pd.DataFrame()
    if not unrealized_pnl_df.empty:
        unrealized_metrics = unrealized_pnl_df.groupby(['room_id', 'trader_id'])['unrealized_pnl'].sum()
    
    # Merge
    grouped = grouped.reset_index()
    if not unrealized_metrics.empty:
        unrealized_metrics = unrealized_metrics.reset_index()
        final = grouped.merge(unrealized_metrics, on=['room_id', 'trader_id'], how='left')
    else:
        final = grouped.copy()
        final['unrealized_pnl'] = 0.0
    final['unrealized_pnl'] = final['unrealized_pnl'].fillna(0.0)
    final['total_pnl'] = final['realized_pnl'] + final['unrealized_pnl']
    
    # Derived Metrics Calculation
    
    # Disposition Coefficient (PGR - PLR)
    denom_gains = final['is_realized_gain'] + final['unrealized_gain']
    denom_losses = final['is_realized_loss'] + final['unrealized_loss']
    
    final['pgr'] = np.where(denom_gains > 0, final['is_realized_gain'] / denom_gains, np.nan)
    final['plr'] = np.where(denom_losses > 0, final['is_realized_loss'] / denom_losses, np.nan)
    final['disposition_coef'] = final['pgr'] - final['plr']
    
    # Holding Period Asymmetry (Loss Hold / Win Hold)
    win_h = final['win_hold'].fillna(0)
    loss_h = final['loss_hold'].fillna(0)
    
    ratio = np.where(
        win_h > 0, 
        loss_h / win_h, 
        np.where(loss_h > 0, 10.0, np.nan)
    )
    final['holding_asymmetry'] = ratio
    
    # Cleanup
    final.reset_index(inplace=True)
    final.rename(columns={'user_id': 'username'}, inplace=True)
    
    return final, df

# Stub functions removed as logic is inline
def _calc_disposition_coef(*args): pass
def _calc_holding_asymmetry(*args): pass
def _calc_regret(*args): pass
def _calc_entry_quality(*args): pass
