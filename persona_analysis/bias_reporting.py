import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
try:
    from persona_analysis.visualizations import plot_single_user_granular
except ImportError:
    from visualizations import plot_single_user_granular


def generate_methodology_doc(output_dir):
    doc_path = os.path.join(output_dir, "METRIC_METHODOLOGY.md")
    
    with open(doc_path, "w") as f:
        f.write("# Guide to Behavioral Trading Metrics\n\n")
        f.write("This guide explains the psychology-based metrics used in your report. These metrics ignore *how much money you made* and instead focus on *how you make decisions*.\n\n")
        
        f.write("## 1. Disposition Bias (The 'Eager Seller')\n")
        f.write("**In Plain English:** Do you sell your winning trades too early but hold onto your losing trades too long?\n\n")
        f.write("**How it works:**\n")
        f.write("Imagine you have two open trades: one is up $100 (Winner), one is down $100 (Loser).\n")
        f.write("- If you consistently sell the Winner to 'lock in profits' but keep the Loser hoping it recovers, you have **Disposition Bias**.\n")
        f.write("- This is dangerous because you cap your upside (small wins) while risking unlimited downside (large losses).\n\n")
        f.write("**The Score:**\n")
        f.write("- **> 0.05 (Positive):** You have the bias. You prefer realizing gains over losses.\n")
        f.write("- **< -0.05 (Negative):** You are a 'Trend Follower'. You prefer cutting losses and holding winners.\n\n")
        
        f.write("## 2. Holding Period Asymmetry (The 'Bag Holder')\n")
        f.write("**In Plain English:** When you are losing money, how long do you wait before you quit? Compared to when you are winning?\n\n")
        f.write("**How it works:**\n")
        f.write("The system measures the stopwatch for every trade.\n")
        f.write("- **Ratio > 1.0:** You hold losing trades longer than winning trades. (e.g. Ratio 2.0 = usually hold losers for 2 minutes, winners for 1 minute).\n")
        f.write("- **Ratio < 1.0:** You cut your losses quickly. This is generally the hallmark of professional risk management.\n\n")
        
        f.write("## 3. Entry Quality (Timing)\n")
        f.write("**In Plain English:** When you press the button to trade, does the market immediately go your way?\n\n")
        f.write("**How it works:**\n")
        f.write("The system looks at the price exactly 5 seconds after you trade.\n")
        f.write("- **Positive Score:** You bought, and 5 seconds later the price went UP. Great timing!\n")
        f.write("- **Negative Score:** You bought, and 5 seconds later the price went DOWN. You might be 'chasing' the market or buying at the top.\n\n")

        f.write("## 4. Regret (The 'Too Early' Exit)\n")
        f.write("**In Plain English:** Did you sell too early and miss out on more profit? Or did you sell at the perfect time before a crash?\n\n")
        f.write("**How it works:**\n")
        f.write("The system looks at the price 60 seconds AFTER you close your trade.\n")
        f.write("- **Positive Score (Regret):** You sold, but the price kept going up. You 'left money on the table'.\n")
        f.write("- **Negative Score (Good Exit):** You sold, and then the price crashed. You got out just in time!\n\n")

        f.write("## 5. MFE & MAE (Path Dependency)\n")
        f.write("**In Plain English:** Did you panic during the trade? Did you leave money on the table?\n")
        f.write("**How it works:** The system checks the price path *during* your holding period.\n")
        f.write("- **MFE (Max Favorable Excursion):** The best price available while you held. If MFE >> PnL, you cut a winner early (Fear).\n")
        f.write("- **MAE (Max Adverse Excursion):** The worst price endured while you held. If MAE >> PnL, you survived a massive drawdown (Gambling/Pain Tolerance).\n\n")

        f.write("## 6. Volatility Adjusted Holding (Risk Time)\n")
        f.write("**In Plain English:** Holding for 5 minutes in a crash is different from holding 5 minutes in a flat market.\n")
        f.write("**How it works:** The system multiplies your holding time by the market volatility.\n")
        f.write("- **High Risk Duration:** You held through a storm.\n")
        f.write("- **Low Risk Duration:** You held through a nap.\n")

    print(f"Methodology doc generated at {doc_path}")

def generate_bias_report(bias_df, output_dir, granular_df=None):
    """
    Generates a Markdown report and associated plots.
    """
    os.makedirs(output_dir, exist_ok=True)
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # 0. Init Output Dir
    generate_methodology_doc(output_dir)
    
    # 1. Visualization
    plot_bias_distributions(bias_df, plots_dir)
    plot_correlations(bias_df, plots_dir)
    
    # 2. User Analysis
    generate_user_reports(bias_df, output_dir, granular_df)
    
    # 3. Generate Markdown Report
    report_path = os.path.join(output_dir, "DISPOSITION_BIAS_REPORT.md")
    
    with open(report_path, "w") as f:
        f.write("# Disposition Bias & Trade Management Report\n\n")
        f.write(f"**Traders Analyzed:** {len(bias_df)}\n\n")
        
        # Section 1: Disposition Bias
        f.write("## 1. Disposition Effect (Realizing Gains vs Losses)\n")
        f.write("The **Disposition Effect** is the tendency of investors to sell assets that have increased in value but keep assets that have dropped in value.\n\n")
        f.write("> **Disposition Coefficient = PGR - PLR**\n")
        f.write("> * **PGR (Propensity to Realize Gains):** Frequency of selling winners / Total opportunities to sell winners.\n")
        f.write("> * **PLR (Propensity to Realize Losses):** Frequency of selling losers / Total opportunities to sell losers.\n\n")
        f.write("**How to Interpret:**\n")
        f.write("* **Positive (> 0.05):** Traders are *selling winners early* and *holding losers*. (Classic Disposition Bias).\n")
        f.write("* **Near Zero (-0.05 to 0.05):** Rational/Neutral trading behavior.\n")
        f.write("* **Negative (< -0.05):** Traders are *cutting losers* and *holding winners* (Trend Following).\n\n")
        
        valid_bias = bias_df.dropna(subset=['disposition_coef'])
        mean_bias = valid_bias['disposition_coef'].mean()
        f.write(f"- **Mean Coefficient:** {mean_bias:.3f}\n")
        f.write(f"- **Valid Samples:** {len(valid_bias)} (traders with both gain and loss opportunities)\n\n")
        
        f.write("![Distribution](plots/disposition_distribution.png)\n\n")
        
        # Top Biased Traders (Filter NaNs)
        f.write("### Top 15 Highest Disposition Bias\n")
        f.write("| Username | Trades | Coef | PGR | PLR | PnL |\n")
        f.write("|---|---|---|---|---|---|\n")
        
        # Sort by Coef Descending

        
        top_biased = valid_bias.sort_values('disposition_coef', ascending=False).head(15)
        for _, row in top_biased.iterrows():
            name = row.get('username', f"ID_{row['trader_id']}")
            f.write(f"| {name} | {row['n_trades']} | {row['disposition_coef']:.3f} | {row.get('pgr',0):.2f} | {row.get('plr',0):.2f} | {row['total_pnl']:,.0f} |\n")
            
        f.write("\n")
        
        # Section 2: Holding Asymmetry
        f.write("## 2. Holding Period Asymmetry\n")
        f.write("This metric measures the **Time Bias**: independently of whether they sell, how long do they wait?\n\n")
        f.write("> **Ratio = Avg Loss Hold Time / Avg Win Hold Time**\n")
        f.write("**How to Interpret:**\n")
        f.write("* **Ratio > 1.0 (e.g., 2.5):**s The trader holds losing positions *2.5x longer* than winning positions. This indicates \"Bag Holding\".\n")
        f.write("* **Ratio < 1.0 (e.g., 0.5):** The trader cuts losers quickly and lets winners run. (Good Risk Management).\n\n")
        
        valid_hold = bias_df.dropna(subset=['holding_asymmetry'])
        median_hold = valid_hold['holding_asymmetry'].median()
        f.write(f"- **Median Ratio:** {median_hold:.2f}\n")
        f.write("![Asymmetry](plots/holding_asymmetry.png)\n\n")
        
        # Section 3: Entry Quality
        f.write("## 3. Entry Quality (Adverse Selection)\n")
        f.write("This score measures the **Immediate Price Movement** (in Pips) 5 seconds after a trade is opened.\n\n")
        f.write("> **Score:** Average Return (in Pips) at T+5s.\n")
        f.write("**How to Interpret:**\n")
        f.write("* **Positive (+5.0):** Immediate profit. The trader has excellent timing or execution speed.\n")
        f.write("* **Negative (-5.0):** Immediate loss. The trader often buys at the top or sells at the bottom (Adverse Selection).\n")
        f.write("* **Zero:** Neutral timing.\n\n")
        
        valid_entry = bias_df.dropna(subset=['entry_quality'])
        mean_entry = valid_entry['entry_quality'].mean()
        f.write(f"- **Mean Score:** {mean_entry:.5f} pips\n")
        f.write("![Entry Quality](plots/entry_quality.png)\n\n")
        
        # Section 4: Correlations
        f.write("## 4. Performance Correlations\n")
        f.write("This matrix shows how bias metrics correlate with Profit (Total PnL) and Activity (N Trades).\n\n")
        f.write("**How to Interpret:**\n")
        f.write("* **Red (Positive):** As one metric goes up, the other goes up.\n")
        f.write("* **Blue (Negative):** As one metric goes up, the other goes down.\n")
        f.write("* *Example:* If 'Entry Quality' has a strong positive correlation with 'Total PnL', it means better entry timing leads to higher profits.\n\n")
        f.write("![Correlations](plots/bias_correlations.png)\n\n")

    print(f"Report generating at {report_path}")

def plot_bias_distributions(df, output_dir):
    sns.set_style("whitegrid")
    
    # Plot Logic (Strip < 10, Hist >= 10)
    def smart_dist_plot(data, color, label, title, filename, limit_range=None):
        plt.figure(figsize=(10, 6))
        
        viz_data = data
        outliers_txt = ""
        if limit_range:
            min_v, max_v = limit_range
            viz_data = data[(data >= min_v) & (data <= max_v)]
            dropped = len(data) - len(viz_data)
            if dropped > 0:
                outliers_txt = f"\n(Zoomed: {min_v} to {max_v}. {dropped} outliers hidden)"

        if len(viz_data) > 0:
            if len(viz_data) < 10:
                # Swarm/Strip plot for few data points
                sns.stripplot(x=viz_data, color=color, size=10, jitter=True)
                # Add mean line
                plt.axvline(viz_data.mean(), color='orange', linestyle='-', label=f'Mean: {viz_data.mean():.2f}')
            else:
                sns.histplot(viz_data, kde=True, bins=min(len(viz_data)//2, 50), color=color)
                plt.axvline(viz_data.mean(), color='orange', linestyle='-', label=f'Mean: {viz_data.mean():.2f}')
                
            plt.axvline(0, color='red', linestyle='--', label='Neutral')
            if 'Asymmetry' in title:
                 plt.axvline(1, color='red', linestyle='--', label='Neutral (1.0)')
                 
            plt.title(title + outliers_txt)
            plt.legend()
            if limit_range:
                 plt.xlim(limit_range)

            # Add Explanatory Text 
            txt = ""
            if "Disposition" in title:
                txt = (
                    "What is this? Measures if traders realize gains quickly but refuse to take losses.\\n"
                    "Right Side (> 0): The 'Eager Seller'. Sells winning trades early to secure profit, but holds losing positions hoping they recover.\\n"
                    "Left Side (< 0): The 'Trend Follower'. Cuts losing trades quickly, but holds winning positions to let profits grow.\\n"
                    "Method: Checked every trade to see if the trader chose to Sell or Hold their Unrealized PnL."
                )
            elif "Asymmetry" in title:
                txt = (
                    "What is this? Measures the 'Time Bias'. Do they hold losing trades longer than winners?\\n"
                    "Ratio > 1.0: 'Bag Holding'. The trader waits much longer to close a loss than a win.\\n"
                    "Ratio < 1.0: 'Disciplined'. The trader cuts losses quickly and lets winners run.\\n"
                    "(e.g. Ratio 2.0 means they hold losers twice as long as winners)"
                )
            elif "Entry Quality" in title:
                txt = (
                    "What is this? Measures if the price moves in their favor immediately after trading.\\n"
                    "Positive (+): Good Timing. The market moved in their favor 5 seconds after entry.\\n"
                    "Negative (-): Bad Timing (Adverse Selection). The market moved against them immediately.\\n"
                    "(Measured in Pips gained/lost at T+5 seconds)"
                )
            elif "Regret" in title:
                 txt = (
                    "What is this? Measures what happened AFTER you closed the trade.\\n"
                    "Positive (+): You 'Left Money on the Table'. The price continued to move in a profitable direction after you sold. (Selling too early).\\n"
                    "Negative (-): Good Exit. The price reversed against your position after you sold. (You got out at the right time).\\n"
                    "(Measured 60 seconds after exit)"
                )

            if txt:
                plt.figtext(0.5, -0.12, txt, wrap=True, horizontalalignment='center', fontsize=9, bbox=dict(facecolor='white', alpha=0.9, pad=5))
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, filename), bbox_inches="tight")
        plt.close()

    # Call helper for each metric
    smart_dist_plot(df['disposition_coef'].dropna(), 'steelblue', 'Disposition', 'Distribution of Disposition Coefficient', "disposition_distribution.png")
    
    # Asymmetry
    h_data = df['holding_asymmetry'].dropna()
    h_data = h_data[h_data < 10]
    smart_dist_plot(h_data, 'orange', 'Asymmetry', 'Holding Period Asymmetry (Loss Hold / Win Hold)', "holding_asymmetry.png")
    
    # Entry Quality
    smart_dist_plot(df['entry_quality'].dropna(), 'green', 'Entry Quality', 'Entry Quality (5s Forward Return in Pips)', "entry_quality.png", limit_range=(-50, 50))
    
    # Regret
    if 'regret_60s' in df.columns:
        smart_dist_plot(df['regret_60s'].dropna(), 'purple', 'Regret', 'Regret Score (60s Post-Exit)', "regret_distribution.png", limit_range=(-50, 50))

def plot_user_entry_quality(df, output_dir):
    """
    Plots the evolution of Entry Quality across sessions for a specific user.
    """
    plt.figure(figsize=(10, 6))
    
    # Temporal Sorting
    data = df.sort_values('room_id').reset_index(drop=True)
    
    if len(data) > 0:
        # Bar chart: X=Session (Room ID), Y=Entry Quality
        colors = ['green' if x >= 0 else 'red' for x in data['entry_quality']]
        
        sns.barplot(x=data.index, y=data['entry_quality'], palette=colors)
        
        plt.axhline(0, color='black', linewidth=1)
        plt.title('Entry Quality by Session (Evolution)')
        plt.ylabel('Entry Quality (Pips)')
        plt.xlabel('Session (Room ID)')
        
        # Add Room Ids as labels if not too many
        if len(data) <= 20:
             plt.xticks(data.index, data['room_id'], rotation=45)
        else:
             # Sparse labels
             plt.xticks(data.index[::5], data['room_id'].iloc[::5], rotation=45)
        
        # Add Explanatory Text
        txt = (
            "What is this? This chart shows your 'Timing Score' for every session you played.\\n"
            "Green Bars (Positive): In this session, the market usually moved in your favor immediately after you traded.\\n"
            "Red Bars (Negative): In this session, the price moved against you immediately (Adverse Selection).\\n"
            "(We check the price 5 seconds after every trade to measure this)"
        )
        plt.figtext(0.5, -0.15, txt, wrap=True, horizontalalignment='center', fontsize=9, bbox=dict(facecolor='white', alpha=0.9, pad=5))
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "entry_quality_history.png"), bbox_inches="tight")
        
    plt.close()

def plot_correlations(df, output_dir):
    cols = ['disposition_coef', 'holding_asymmetry', 'entry_quality', 'total_pnl', 'n_trades']
    corr_data = df[cols].corr()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_data, annot=True, cmap='coolwarm', center=0, fmt='.2f')
    plt.title('Correlation Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "bias_correlations.png"))
    plt.close()

from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

def _process_single_user(username, user_df, users_dir, user_granular_df=None):
    if pd.isna(username): return
    
    #Users must have > 1 session played
    if len(user_df) <= 1:
        return
        
    valid_sessions = user_df[user_df['n_trades'] >= 5]
    
    if len(valid_sessions) == 0:
        return
        
    safe_username = "".join([c for c in str(username) if c.isalnum() or c in (' ', '.', '_')]).strip()
    user_path = os.path.join(users_dir, safe_username)
    os.makedirs(user_path, exist_ok=True)
    
    # 1. User Aggregate Plots
    if len(valid_sessions) > 1:
        user_plots_dir = os.path.join(user_path, "plots")
        os.makedirs(user_plots_dir, exist_ok=True)
        plot_bias_distributions(valid_sessions, user_plots_dir)
        plot_user_entry_quality(valid_sessions, user_plots_dir) 
        
        # 1b. Granular Plots
        if user_granular_df is not None and not user_granular_df.empty:
            plot_single_user_granular(user_granular_df, user_path)
    
    # 2. User Aggregate Report
    user_report_path = os.path.join(user_path, "USER_AGGREGATE_REPORT.md")
    with open(user_report_path, "w") as f:
        f.write(f"# Analysis for User: {username}\n\n")
        f.write(f"**Total Sessions (Analyzed):** {len(valid_sessions)} (Filtered <5 trades)\n")
        f.write(f"**Total Profit:** {valid_sessions['total_pnl'].sum():,.0f}\n\n")
        
        
        # Weighted Aggregation (by n_trades)
        
        # Weighted Average by n_trades
        total_trades = valid_sessions['n_trades'].sum()
        
        # Weighted Disposition Coef
        w_disp = (valid_sessions['disposition_coef'] * valid_sessions['n_trades']).sum() / total_trades if total_trades > 0 else 0
        
        # Weighted Entry Quality
        w_eq = (valid_sessions['entry_quality'] * valid_sessions['n_trades']).sum() / total_trades if total_trades > 0 else 0
        
        f.write("## Aggregate Bias Metrics (Weighted by Volume)\n")
        f.write(f"- **Avg Disposition Coef:** {w_disp:.3f}\n")
        f.write(f"- **Avg Holding Asymmetry:** {valid_sessions['holding_asymmetry'].median():.2f} (Median preserved)\n")
        f.write(f"- **Avg Entry Quality:** {w_eq:.5f} pips\n\n")
        
    # 3. Per-Session Drilldown
    for _, row in valid_sessions.iterrows():
        session_dir_name = f"{row['room_id']}_{row['trader_id']}"
        session_path = os.path.join(user_path, session_dir_name)
        os.makedirs(session_path, exist_ok=True)
        
        scorecard_path = os.path.join(session_path, "SESSION_SCORECARD.md")
        with open(scorecard_path, "w") as f:
            f.write(f"# Session Scorecard\n")
            f.write(f"**Room:** {row['room_id']} | **TraderID:** {row['trader_id']}\n\n")
            
            f.write("## Performance\n")
            f.write(f"- **PnL:** {row['total_pnl']:,.0f}\n")
            f.write(f"- **Trades:** {row['n_trades']}\n")
            f.write(f"- **Win Rate:** {(row.get('is_realized_gain',0)/(row['n_trades'] or 1))*100:.1f}%\n\n")
            
            f.write("## Behavioral Bias Metrics\n")
            f.write(f"### 1. Disposition Coefficient: {row['disposition_coef']:.3f}\n")
            f.write(f"> (Target: Near 0.0. >0.05 is Bias)\n")
            f.write(f"- PGR (Gain Propensity): {row.get('pgr',0):.2f}\n")
            f.write(f"- PLR (Loss Propensity): {row.get('plr',0):.2f}\n\n")
            
            f.write(f"### 2. Holding Asymmetry: {row['holding_asymmetry']:.2f}\n")
            f.write(f"> (Target: < 1.0. >1.0 is Bag Holding)\n")
            f.write(f"- Avg Win Hold: {row.get('win_hold',0):.1f}s\n")
            f.write(f"- Avg Loss Hold: {row.get('loss_hold',0):.1f}s\n\n")
            
            f.write(f"### 3. Entry Quality: {row['entry_quality']:.5f} pips\n")
            f.write(f"> (Target: > 0. Positive is good timing)\n\n")


def generate_user_reports(bias_df, output_root, granular_df=None):
    """
    Generates hierarchical reports for each user in PARALLEL.
    """
    users_dir = os.path.join(output_root, "user_reports")
    os.makedirs(users_dir, exist_ok=True)
    
    print(f"Generating Per-User Reports in {users_dir}...")
    
    # Get unique users
    if 'username' not in bias_df.columns:
        print("Warning: 'username' column missing. Skipping per-user reports.")
        return

    unique_users = bias_df['username'].unique()
    

    tasks = []
    
    grouped = bias_df.groupby('username')
    
    for username, group in grouped:
        # Filter granular data
        u_granular = None
        if granular_df is not None and 'username' in granular_df.columns:
            u_granular = granular_df[granular_df['username'] == username]
            
        tasks.append((username, group, users_dir, u_granular))
        
    print(f"Starting parallel generation with {min(os.cpu_count(), 20)} workers...")
    
    with ProcessPoolExecutor(max_workers=min(os.cpu_count(), 24)) as executor:
        futures = {executor.submit(_process_single_user, u, df, d, g): u for u, df, d, g in tasks}
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="Generating User Reports"):
            try:
                future.result()
            except Exception as e:
                print(f"Error processing user report: {e}")
