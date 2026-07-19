import os
import psycopg2
import pandas as pd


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

def get_db_connection():
    try:
        conn = psycopg2.connect(
            host=DB_HOST,
            database=DB_NAME,
            user=DB_USER,
            password=DB_PASS,
            port=DB_PORT
        )
        return conn
    except Exception as e:
        print(f"Error connecting to database '{DB_NAME}': {e}")
        return None

def fetch_data(room_ids=None):
    conn = get_db_connection()
    if not conn:
        return None
    
    where_clause = "WHERE had_activity = TRUE"
    params = []
    
    if room_ids:

        if isinstance(room_ids, int):
            room_ids = [room_ids]
            
        if len(room_ids) == 1:
            where_clause += " AND room_id = %s"
            params.append(room_ids[0])
        else:
            where_clause += " AND room_id IN %s"
            params.append(tuple(room_ids))
    
    query = f"""
    SELECT 
        trader_id,
        room_id,
        user_id,
        pnl,
        pnl_percentage,
        return_on_volume,
        total_volume,
        client_deals_count,
        incoming_calls_count,
        answered_calls_count,
        incoming_calls_volume,
        outgoing_calls_volume,
        eb_market_maker_volume,
        position_abs_avg,
        position_reversal,
        broken_position_count,
        limit_break_area,
        news_reaction,
        news_vote_accuracy,
        online_time,
        had_activity,
        clients_quote_hit_count,
        clients_quote_unreasonable_count
    FROM fact_trader_metrics
    {where_clause}
    """
    
    try:
        df = pd.read_sql_query(query, conn, params=params)
        conn.close()
        return df
    except Exception as e:
        print(f"Error fetching data: {e}")
        if conn: conn.close()
        return None
