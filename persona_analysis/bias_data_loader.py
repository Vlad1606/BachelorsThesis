import pandas as pd
import numpy as np
import psycopg2
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from tqdm import tqdm
import os

DB_HOST = os.environ.get("DB_HOST", "localhost")
DB_USER = os.environ.get("DB_USER", "sim1_user")
DB_PASS = os.environ.get("DB_PASSWORD", "secure_password")
DB_PORT = os.environ.get("DB_PORT", "5440")

def detect_db_name():
    env_db_name = os.environ.get("DB_NAME")
    if env_db_name:
        return env_db_name

    # Try default candidates
    candidates = ["sim1_production", "sim_analysis", "sim_analysis_large"]
    for db in candidates:
        try:
            conn = psycopg2.connect(
                host=DB_HOST,
                database=db,
                user=DB_USER,
                password=DB_PASS,
                port=DB_PORT
            )
            cur = conn.cursor()
            cur.execute("""
                SELECT EXISTS (
                    SELECT FROM information_schema.tables 
                    WHERE table_name = 'fact_trader_metrics'
                );
            """)
            exists = cur.fetchone()[0]
            cur.close()
            conn.close()
            if exists:
                return db
        except Exception:
            continue
    return "sim_analysis"

DB_NAME = detect_db_name()

DB_PARAMS = {
    "host": DB_HOST,
    "database": DB_NAME,
    "user": DB_USER,
    "password": DB_PASS,
    "port": DB_PORT
}

def get_db_connection():
    try:
        return psycopg2.connect(**DB_PARAMS)
    except Exception as e:
        print(f"Error connecting to database '{DB_NAME}': {e}")
        return None


# PARALLEL DATA FETCHING


def parallel_fetch(fetch_func, all_ids, desc="Fetching data", chunk_size=20, max_workers=10):
    """Parallel Data Fetch"""
    chunks = [all_ids[i:i + chunk_size] for i in range(0, len(all_ids), chunk_size)]
    results = []
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_chunk = {executor.submit(fetch_func, DB_PARAMS, chunk): chunk for chunk in chunks}
        
        for future in tqdm(as_completed(future_to_chunk), total=len(chunks), desc=desc):
            try:
                df = future.result()
                if not df.empty:
                    results.append(df)
            except Exception as e:
                print(f"Chunk fetch failed: {e}")
                
    if not results:
        return pd.DataFrame()
        
    return pd.concat(results, ignore_index=True)

def _query_deals(db_params, room_ids):
    conn = psycopg2.connect(**db_params)
    query = f"""
    SELECT 
        d.deal_id, d.room_id, d.trade_ts, d.price, d.amount, d.direction,
        d.market_maker_id, d.market_taker_id,
        tm.trader_type as maker_type, tm.user_id as maker_user_id,
        tt.trader_type as taker_type, tt.user_id as taker_user_id
    FROM fact_deals d
    LEFT JOIN dim_trader tm ON d.market_maker_id = tm.trader_id
    LEFT JOIN dim_trader tt ON d.market_taker_id = tt.trader_id
    WHERE d.room_id IN %s
    """
    try:
        df = pd.read_sql_query(query, conn, params=(tuple(room_ids),))
        return df
    finally:
        conn.close()

def _query_orderbook(db_params, room_ids):
    conn = psycopg2.connect(**db_params)

    query = f"""
    SELECT room_id, timestamp, mid_price, best_bid, best_ask
    FROM fact_orderbook_snapshots 
    WHERE room_id IN %s
    AND (mid_price > 0 OR best_bid > 0 OR best_ask > 0)
    ORDER BY timestamp ASC
    """
    try:
        df = pd.read_sql_query(query, conn, params=(tuple(room_ids),))
        
        if not df.empty:
            df['mid_price'] = df['mid_price'].fillna(df['best_bid']).fillna(df['best_ask'])
            
            # Drop the helpers to save memory
            df.drop(columns=['best_bid', 'best_ask'], inplace=True)
            
            # Final clean to ensure we only have valid prices
            df = df[df['mid_price'] > 0].copy()
            
            # Volatility Estimation (60s rolling)
            df['prev_price'] = df.groupby('room_id')['mid_price'].shift(1)
            df['log_ret'] = np.log(df['mid_price'] / df['prev_price'])
            
            df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')
            df.set_index('datetime', inplace=True)
            
            df['volatility'] = df.groupby('room_id')['log_ret'].transform(
                lambda x: x.rolling('60s').std()
            )
            
            df.reset_index(drop=True, inplace=True)
            df.drop(columns=['prev_price', 'log_ret'], inplace=True)
            

            df['volatility'] = df['volatility'].bfill().fillna(0.0001)

        return df
    finally:
        conn.close()

class BiasDataLoader:
    def __init__(self, room_ids):
        self.room_ids = room_ids
        self.deals_df = None
        self.orderbook_df = None
        self.outcomes_df = None
        self.unrealized_pnl_df = None

    def load_data(self):
        """Fetches all required data in parallel."""
        print("Loading Deals...")
        self.deals_df = parallel_fetch(_query_deals, self.room_ids, desc="Fetching Deals")
        
        print("Loading Orderbook (with Fallback)...")
        self.orderbook_df = parallel_fetch(_query_orderbook, self.room_ids, desc="Fetching Orderbook")
        
        return len(self.deals_df), len(self.orderbook_df)
    def reconstruct_outcomes(self):
        """
        Reconstructs trade outcomes (Realized) and Unrealized PnL (Open).
        Returns: (outcomes_df, unrealized_pnl_df)
        """
        if self.deals_df is None or self.deals_df.empty:
            return pd.DataFrame(), pd.DataFrame()
            
        print("Reconstructing Trade Outcomes (Parallelized)...")
        # Parallel Execution Strategy
        unique_rooms = self.deals_df['room_id'].unique()
        room_chunks = np.array_split(unique_rooms, min(len(unique_rooms), 20))
        
        tasks = []
        for chunk in room_chunks:
            if len(chunk) == 0: continue
            
            # Subset data for this chunk
            chunk_deals = self.deals_df[self.deals_df['room_id'].isin(chunk)].copy()
            chunk_ob = pd.DataFrame()
            if self.orderbook_df is not None and not self.orderbook_df.empty:
                chunk_ob = self.orderbook_df[self.orderbook_df['room_id'].isin(chunk)].copy()
            
            tasks.append((chunk_deals, chunk_ob))
            
        # Run Parallel
        outcomes_list = []
        pnl_list = []
        
        with ProcessPoolExecutor(max_workers=20) as executor:
            futures = {executor.submit(reconstruct_trade_outcomes_vectorized, d, o): i for i, (d, o) in enumerate(tasks)}
            
            for future in tqdm(as_completed(futures), total=len(futures), desc="Processing Trade/OB Chunks"):
                try:
                    res_deals, res_pnl = future.result()
                    outcomes_list.append(res_deals)
                    pnl_list.append(res_pnl)
                except Exception as e:
                    print(f"Error processing chunk: {e}")
                    
        if not outcomes_list:
            return pd.DataFrame(), pd.DataFrame()
            
        self.outcomes_df = pd.concat(outcomes_list, ignore_index=True)
        self.unrealized_pnl_df = pd.concat(pnl_list, ignore_index=True)
        
        return self.outcomes_df, self.unrealized_pnl_df


# CORE LOGIC: VECTORIZED RECONSTRUCTION


def reconstruct_trade_outcomes_vectorized(deals_df, orderbook_df):
    """Vectorized Trade Reconstruction (Decomp -> Position -> Market -> PnL)"""
    # 1. Unpack Deals (Maker + Taker perspectives)

    # Maker perspective
    makers = deals_df[
        ((deals_df['maker_type'] == 0) | (deals_df['maker_user_id'].notna() & deals_df['maker_type'].isna())) & 
        (deals_df['maker_user_id'].notna())
    ].copy()
    makers['trader_id'] = makers['market_maker_id']
    makers['user_id'] = makers['maker_user_id']
    makers['role'] = 'maker'
    # Market Maker Identification
    # Isolate Maker events and map direction to logical side (Buy/Sell).
    makers['side'] = np.where(makers['direction'] == 0, 'sell', 'buy') 
    
    # Taker perspective
    takers = deals_df[
        ((deals_df['taker_type'] == 0) | (deals_df['taker_user_id'].notna() & deals_df['taker_type'].isna())) &
        (deals_df['taker_user_id'].notna())
    ].copy()
    takers['trader_id'] = takers['market_taker_id']
    takers['user_id'] = takers['taker_user_id']
    takers['role'] = 'taker'
    # Taker side matched deal direction: 0=Buy, 1=Sell
    takers['side'] = np.where(takers['direction'] == 0, 'buy', 'sell')
    
    # Combine
    cols = ['room_id', 'trader_id', 'user_id', 'deal_id', 'trade_ts', 'price', 'amount', 'side', 'role']
    df = pd.concat([makers[cols], takers[cols]], ignore_index=True)
    df.sort_values(['room_id', 'trader_id', 'trade_ts'], inplace=True)
    df.reset_index(drop=True, inplace=True) 
    
    del makers, takers

    # 2. Vectorized Position Calculation
    # Signed Quantity: Buy = +amount, Sell = -amount
    df['signed_qty'] = np.where(df['side'] == 'buy', df['amount'], -df['amount'])
    
    # Group by Trader to calculate cumulative position
    # This assumes 'df' is sorted by ts.
    df['pos_after'] = df.groupby(['room_id', 'trader_id'])['signed_qty'].cumsum()
    df['pos_before'] = df['pos_after'] - df['signed_qty']
    
    
    pos_before = df['pos_before'].values
    pos_after = df['pos_after'].values
    
    # Trade Classification (Open vs. Close)
    # A trade is classified as 'Closing' if it reduces the absolute magnitude of the current position
    # or flips the position sign (Reversal).
    
    is_closing = (np.abs(pos_after) < np.abs(pos_before)) | (np.sign(pos_before) != np.sign(pos_after))
    is_closing = is_closing & (pos_before != 0)
    
    df['is_exit'] = is_closing
    
    # 3. PnL Attribution (FIFO)
    
    exit_pnls = np.zeros(len(df))
    avg_entry_prices = np.zeros(len(df))
    
    # Convert to numpy for the loop
    prices = df['price'].values
    signed_qtys = df['signed_qty'].values
    deal_ids = df['deal_id'].values
    
    # Group indices
    groups = df.groupby(['room_id', 'trader_id']).indices 
    
    # Pre-calculate common arrays
    
    # Result lists
    unrealized_pnl_data = [] #(room, trader, qty, avg_price, last_price, unrealized_pnl)
    
    # Pre-fetch last prices for Unrealized PnL
    last_prices = {} 
    if orderbook_df is not None and not orderbook_df.empty:
        # Get last price per room
        last_prices = orderbook_df.sort_values('timestamp').groupby('room_id')['mid_price'].last().to_dict()

    print(f"  -> Processing {len(groups)} trader sessions for PnL & Holding Time directly...")
    
    from collections import deque
    
    holding_times = np.zeros(len(df)) # Store avg holding time per deal (seconds)
    inventory_pnls = np.zeros(len(df)) # Store Unrealized PnL of held inventory AT the time of trade

    
    # Loop over traders
    for (rid, tid), idxs in groups.items():
        # Trader state
        current_pos = 0
        avg_price = 0.0
        
        # FIFO Queue Management
        # Maintains a queue of open inventory lots (Quantity, Price, Timestamp) to track cost basis.
        position_queue = deque()
        
        # Sort indices
        idxs = np.sort(idxs)
        
        for idx in idxs:
            qty = signed_qtys[idx]
            price = prices[idx]
            ts = df.at[idx, 'trade_ts'] 

            
            # Store current avg_price for this transaction (Entry Price for this exit)
            avg_entry_prices[idx] = avg_price
            
            # PnL & FIFO Logic
            is_reduction = False
            
            if current_pos != 0:
                if (current_pos > 0 and qty < 0) or (current_pos < 0 and qty > 0):
                    is_reduction = True
            
            realized_pnl = 0.0
            avg_hold_duration = 0.0
            
            if is_reduction:
                # CLOSE LOGIC (FIFO)
                qty_to_close = abs(qty)
                matched_duration_sum = 0.0
                matched_qty_sum = 0.0
                
                if qty_to_close > abs(current_pos):
                    closing_portion = abs(current_pos)
                else:
                    closing_portion = qty_to_close
                    
                # Process Queue
                remaining = closing_portion
                
                while remaining > 0 and position_queue:
                    q_qty, q_px, q_ts = position_queue[0]
                    q_abs = abs(q_qty)
                    
                    if q_abs <= remaining:
                        # Consume full queue item
                        popped_qty, popped_px, popped_ts = position_queue.popleft()
                        matched = abs(popped_qty)
                        
                        duration = ts - popped_ts
                        matched_duration_sum += duration * matched
                        matched_qty_sum += matched
                        remaining -= matched
                    else:
                        # Consume partial queue item
                        reduce_by = remaining
                        new_qty = q_qty - (np.sign(q_qty) * reduce_by)
                        position_queue[0] = (new_qty, q_px, q_ts)
                        
                        duration = ts - q_ts
                        matched_duration_sum += duration * remaining
                        matched_qty_sum += remaining
                        remaining = 0
                        
                if matched_qty_sum > 0:
                    avg_hold_duration = matched_duration_sum / matched_qty_sum
                    holding_times[idx] = avg_hold_duration

                qty_closing = 0
                if abs(qty) >= abs(current_pos):
                    qty_closing = -current_pos # Close entire previous pos
                else:
                    qty_closing = qty # Close part
                
                realized_pnl = -1 * qty_closing * (price - avg_price)
                exit_pnls[idx] = realized_pnl
                
                # Update position
                current_pos += qty
                
                # Add to Queue
                if (np.sign(current_pos) == np.sign(qty)) and (current_pos != 0):
                    avg_price = price
                    
                    # Add the "New Open" portion to FIFO queue
                    new_open_qty = qty + closing_portion 
                    remainder = qty - qty_closing
                    position_queue.append((remainder, price, ts))
                    
            else:
                # OPEN LOGIC
                # Update VWAP
                total_val = (current_pos * avg_price) + (qty * price)
                current_pos += qty
                if current_pos != 0:
                    avg_price = total_val / current_pos
                else:
                    avg_price = 0
                    
                # Add to FIFO Queue
                position_queue.append((qty, price, ts))
                
            unrealized_pnl_at_t = 0.0
            if position_queue:
                # Iterate queue without popping
                for q_qty, q_px, q_ts in position_queue:
                    unrealized_pnl_at_t += (price - q_px) * q_qty
            
            inventory_pnls[idx] = unrealized_pnl_at_t

                    
        if current_pos != 0:
            final_price = last_prices.get(rid, 0)
            if final_price > 0:
                unrealized_pnl = (final_price - avg_price) * current_pos
                
                unrealized_pnl_data.append({
                    'room_id': rid,
                    'trader_id': tid,
                    'final_qty': current_pos,
                    'avg_price': avg_price,
                    'mark_price': final_price,
                    'unrealized_pnl': unrealized_pnl
                })
        
    df['exit_pnl'] = exit_pnls
    df['pos_avg_price'] = avg_entry_prices
    df['holding_time'] = holding_times
    df['inventory_pnl'] = inventory_pnls # Continuous Unrealized PnL
    
    # 4. Merge Orderbook for Regret/Entry 

    if orderbook_df is not None and not orderbook_df.empty:
        print("  -> Merging orderbook data...")
        df.sort_values('trade_ts', inplace=True)
        orderbook_df.sort_values('timestamp', inplace=True)
        
        
        # Temporal Alignment (Merge AsOf)
        
        augmented_dfs = []
        for rid in df['room_id'].unique():
            sub_deals = df[df['room_id'] == rid].copy().reset_index(drop=True)
            sub_ob = orderbook_df[orderbook_df['room_id'] == rid].copy()
            
            if sub_ob.empty:
                augmented_dfs.append(sub_deals)
                continue
            
            # Helper for future price
            def get_future_price(deals, book, offset_sec, base_col='trade_ts', tol=5):
                # Calculate future target time
                deals_future = deals.assign(ts_future = deals[base_col] + offset_sec)
                # Sort for asof merge
                deals_future.sort_values('ts_future', inplace=True) 
                
                merged = pd.merge_asof(
                    deals_future,
                    book[['timestamp', 'mid_price', 'volatility']],
                    left_on='ts_future',
                    right_on='timestamp',
                    direction='nearest',
                    tolerance=tol 
                )
                return merged['mid_price'].values, merged.get('volatility', pd.Series(0.0001)).values
            
            # Sort explicitly
            sub_deals.sort_values('trade_ts', inplace=True)
            sub_ob.sort_values('timestamp', inplace=True)
            
            # TIMESTAMP AUDIT & FIX 
            # 1. Volatility at Entry
            # Locate the market volatility at the precise moment the position was effectively opened (Entry Time).
            # For Closing trades, Entry Time = Exit Time - Holding Duration.
            sub_deals['actual_entry_ts'] = sub_deals['trade_ts'] - sub_deals['holding_time']
            
            temp_deals = sub_deals.sort_values('actual_entry_ts')
            vol_merged = pd.merge_asof(
                temp_deals,
                sub_ob[['timestamp', 'volatility']],
                left_on='actual_entry_ts',
                right_on='timestamp',
                direction='backward',
                tolerance=60 
            )
            # Align back
            vol_map = dict(zip(vol_merged['deal_id'], vol_merged['volatility']))
            sub_deals['volatility_entry'] = sub_deals['deal_id'].map(vol_map).fillna(0.0001)

            # 2. Entry Quality (T+5s)
            sub_deals['fwd_5s'], _ = get_future_price(sub_deals, sub_ob, 5, 'trade_ts', tol=5)
            
            # 3. Regret Analysis (T+30s, T+60s)
            sub_deals['fwd_30s'], _ = get_future_price(sub_deals, sub_ob, 30, 'trade_ts', tol=10)
            sub_deals['fwd_60s'], _  = get_future_price(sub_deals, sub_ob, 60, 'trade_ts', tol=10)
            
            # 4. Volatility Adjusted Holding Time
            sub_deals['holding_time_vol_adj'] = sub_deals['holding_time'] * (sub_deals['volatility_entry'] * 100)
            
            # 5. Path Dependency (MFE / MAE)

            ob_ts = sub_ob['timestamp'].values
            ob_mid = sub_ob['mid_price'].values
            
            mfe_vals = []
            mae_vals = []
            
            # Arrays for Loop
            deal_exits = sub_deals['trade_ts'].values
            deal_holds = sub_deals['holding_time'].values
            deal_sides = sub_deals['side'].values
            deal_cost_basis = sub_deals['pos_avg_price'].values # Entry Price
            
            for i in range(len(sub_deals)):
                h_time = deal_holds[i]
                if h_time <= 1: 
                    mfe_vals.append(0.0)
                    mae_vals.append(0.0)
                    continue
                
                t_end = deal_exits[i]
                t_start = t_end - h_time
                entry_px = deal_cost_basis[i]
                closing_side = deal_sides[i] 
                
                # Slicing
                idx_start = np.searchsorted(ob_ts, t_start)
                idx_end = np.searchsorted(ob_ts, t_end)
                
                if idx_start >= idx_end:
                    mfe_vals.append(0.0)
                    mae_vals.append(0.0)
                    continue
                
                window_prices = ob_mid[idx_start:idx_end]
                if len(window_prices) == 0:
                    mfe_vals.append(0.0)
                    mae_vals.append(0.0)
                    continue

                min_p = np.min(window_prices)
                max_p = np.max(window_prices)
                
                # MFE/MAE Logic relative to POSITION Direction
                if closing_side == 'buy':
                    # We are Closing a SHORT (Buying back).
                    # Position was SHORT.
                    # MFE (Max Profit): Entry - MinPrice
                    # MAE (Max Loss): MaxPrice - Entry
                    mfe = entry_px - min_p
                    mae = max_p - entry_px
                else: 
                    # We are Closing a LONG (Selling).
                    # Position was LONG.
                    # MFE: MaxPrice - Entry
                    # MAE: Entry - MinPrice
                    mfe = max_p - entry_px
                    mae = entry_px - min_p
                    
                mfe_vals.append(mfe)
                mae_vals.append(mae)
            
            sub_deals['mfe'] = mfe_vals
            sub_deals['mae'] = mae_vals
            
            augmented_dfs.append(sub_deals)
            
        df = pd.concat(augmented_dfs, ignore_index=True)
        
    unrealized_pnl_df = pd.DataFrame(unrealized_pnl_data)
    
    return df, unrealized_pnl_df
