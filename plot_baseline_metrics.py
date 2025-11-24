import pandas as pd
import matplotlib.pyplot as plt
import os

DATA_DIR = "data"
PLOTS_DIR = "plots"
LOG_PATH = os.path.join(DATA_DIR, "baseline_training_log.csv")

def main():
    if not os.path.exists(LOG_PATH):
        print(f"Log file not found at {LOG_PATH}")
        return

    try:
        df = pd.read_csv(LOG_PATH)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return
    
    if len(df) < 2:
        print("Not enough data to plot.")
        return

    # Window size
    WINDOW = 100
    
    # Compute rolling metrics
    # We use min_periods=1 to allow plotting from the start, but it smooths out as data comes in
    df['rolling_velocity'] = df['episode_mean_velocity'].rolling(window=WINDOW, min_periods=1).mean()
    
    # Success = 1 - failed (since failed=1 means failure)
    df['success'] = 1 - df['failed']
    df['rolling_success_pct'] = df['success'].rolling(window=WINDOW, min_periods=1).mean() * 100.0
    
    os.makedirs(PLOTS_DIR, exist_ok=True)
    
    # Plot 1: Mean Window Velocity
    plt.figure(figsize=(10, 6))
    plt.plot(df['timesteps'], df['rolling_velocity'], color='tab:blue', linewidth=2, label='Rolling Mean Velocity')
    plt.title(f"Baseline: Mean Forward Velocity (Rolling Window {WINDOW})")
    plt.xlabel("Timesteps")
    plt.ylabel("Velocity (m/s)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    out_path1 = os.path.join(PLOTS_DIR, "baseline_velocity.png")
    plt.savefig(out_path1)
    print(f"Saved plot to {out_path1}")
    plt.close()
    
    # Plot 2: Success Rate
    plt.figure(figsize=(10, 6))
    plt.plot(df['timesteps'], df['rolling_success_pct'], color='tab:green', linewidth=2, label='Rolling Success Rate')
    plt.title(f"Baseline: Success Rate (Rolling Window {WINDOW})")
    plt.xlabel("Timesteps")
    plt.ylabel("Success Rate (%)")
    plt.ylim(-5, 105) # Keep it 0-100 roughly
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    out_path2 = os.path.join(PLOTS_DIR, "baseline_success_rate.png")
    plt.savefig(out_path2)
    print(f"Saved plot to {out_path2}")
    plt.close()

if __name__ == "__main__":
    main()
