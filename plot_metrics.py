import pandas as pd
import matplotlib.pyplot as plt
import glob
import os
import numpy as np

DATA_DIR = "data"
PLOTS_DIR = "plots"
PREFERENCES_PATH = os.path.join(DATA_DIR, "preferences.csv")

def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    
    # 1. Load Evaluation Data
    eval_files = glob.glob(os.path.join(DATA_DIR, "eval_iter_*.csv"))
    if not eval_files:
        print("No evaluation files found in data/")
        return

    data = []
    for f in eval_files:
        try:
            df = pd.read_csv(f)
            # Extract iteration from filename or column
            if 'iteration' in df.columns:
                iteration = df['iteration'].iloc[0]
            else:
                # Fallback to filename
                basename = os.path.basename(f)
                iteration = int(basename.replace("eval_iter_", "").replace(".csv", ""))
            
            # Calculate metrics
            # Speed = meters / time. Time = steps / 30 fps
            # Avoid division by zero
            df['time_s'] = df['steps'] / 30.0
            df['speed'] = df.apply(lambda row: row['meters_covered'] / row['time_s'] if row['time_s'] > 0 else 0, axis=1)
            
            avg_speed = df['speed'].mean()
            
            # Success rate (Not fallen)
            # 'fell' column is boolean. True if fell.
            # We want fraction of False.
            success_rate = (~df['fell']).mean()
            
            data.append({
                "iteration": iteration,
                "avg_speed": avg_speed,
                "success_rate": success_rate,
                "n_episodes": len(df)
            })
        except Exception as e:
            print(f"Error reading {f}: {e}")

    if not data:
        print("No valid data found.")
        return

    results_df = pd.DataFrame(data)
    results_df = results_df.sort_values("iteration")
    
    # 2. Load Preferences to get Label Counts
    # Policy i is trained on labels from 0 to i-1.
    
    label_counts = {i: 0 for i in results_df['iteration']}
    
    if os.path.exists(PREFERENCES_PATH):
        try:
            pref_df = pd.read_csv(PREFERENCES_PATH)
            # Filter out skips (-1.0)
            valid_prefs = pref_df[pref_df['label'] != -1.0]
            
            # Count labels per iteration (of the clips)
            if 'iteration' in valid_prefs.columns:
                counts_per_iter = valid_prefs['iteration'].value_counts().sort_index()
            else:
                # If iteration column missing, assume uniform or just count total
                print("Warning: 'iteration' column missing in preferences.csv. Cannot map labels to iterations accurately.")
                counts_per_iter = {}

            # Map to cumulative labels available for training
            labels_map = {}
            max_iter = int(results_df['iteration'].max())
            
            running_count = 0
            for i in range(max_iter + 2): # Go a bit beyond
                labels_map[i] = running_count
                # Add labels collected during this iteration to be used for next
                count = counts_per_iter.get(i, 0)
                running_count += count
                    
            results_df['num_labels'] = results_df['iteration'].map(labels_map).fillna(0)
        except Exception as e:
            print(f"Error processing preferences: {e}")
            results_df['num_labels'] = 0
    else:
        results_df['num_labels'] = 0

    print("Results Summary:")
    print(results_df[['iteration', 'num_labels', 'avg_speed', 'success_rate']])

    # 3. Plotting
    
    # Plot 1: Average Forward Speed vs Iteration
    plt.figure(figsize=(10, 6))
    plt.plot(results_df['iteration'], results_df['avg_speed'], marker='o', linewidth=2, label='Speed')
    plt.title("Average Forward Speed vs. Iteration")
    plt.xlabel("Iteration")
    plt.ylabel("Speed (m/s)")
    plt.grid(True, alpha=0.3)
    if len(results_df) > 1:
        plt.xticks(results_df['iteration'])
    
    plot_path1 = os.path.join(PLOTS_DIR, "speed_vs_iteration.png")
    plt.savefig(plot_path1)
    print(f"Saved plot to {plot_path1}")
    plt.close()

    # Plot 2: Success Rate (Non-fallen) vs Iteration
    plt.figure(figsize=(10, 6))
    plt.plot(results_df['iteration'], results_df['success_rate'], marker='o', color='green', linewidth=2, label='Success Rate')
    plt.title("Success Rate (Non-Fallen) vs. Iteration")
    plt.xlabel("Iteration")
    plt.ylabel("Success Rate (0-1)")
    plt.ylim(-0.05, 1.05)
    plt.grid(True, alpha=0.3)
    if len(results_df) > 1:
        plt.xticks(results_df['iteration'])
    
    plot_path2 = os.path.join(PLOTS_DIR, "success_rate_vs_iteration.png")
    plt.savefig(plot_path2)
    print(f"Saved plot to {plot_path2}")
    plt.close()
    
    # Plot 3: Performance vs Number of Labels (Combined)
    fig, ax1 = plt.subplots(figsize=(10, 6))

    color = 'tab:blue'
    ax1.set_xlabel('Number of Labels')
    ax1.set_ylabel('Speed (m/s)', color=color)
    ax1.plot(results_df['num_labels'], results_df['avg_speed'], marker='o', color=color)
    ax1.tick_params(axis='y', labelcolor=color)

    ax2 = ax1.twinx()
    color = 'tab:green'
    ax2.set_ylabel('Success Rate', color=color)
    ax2.plot(results_df['num_labels'], results_df['success_rate'], marker='s', linestyle='--', color=color)
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.set_ylim(-0.05, 1.05)

    plt.title("Performance vs. Number of Labels")
    fig.tight_layout()
    
    plot_path3 = os.path.join(PLOTS_DIR, "performance_vs_labels.png")
    plt.savefig(plot_path3)
    print(f"Saved plot to {plot_path3}")
    plt.close()

if __name__ == "__main__":
    main()
