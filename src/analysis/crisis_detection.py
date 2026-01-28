"""
Crisis Detection Logic.
Implements a rolling window anomaly detector on sentiment scores.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pathlib

def detect_crisis(input_path: str, output_dir: str):
    print(f"Loading data from {input_path}")
    df = pd.read_parquet(input_path)
    
    # Ensure we have date/hour
    if 'tweet_created' not in df.columns:
        print("Error: 'tweet_created' column missing.")
        return

    df['tweet_created'] = pd.to_datetime(df['tweet_created'])
    
    # Sort by time
    df = df.sort_values('tweet_created')
    
    # Map sentiment to numeric (negative=-1, neutral=0, positive=1)
    sentiment_map = {'negative': -1, 'neutral': 0, 'positive': 1}
    df['sentiment_score'] = df['airline_sentiment'].map(sentiment_map)
    
    # Resample to hourly average sentiment
    # We aggregate by hour to see 'spikes'
    hourly = df.set_index('tweet_created').resample('h')['sentiment_score'].mean()
    
    # Calculate Rolling Stats (e.g., 24h window)
    window = 24
    rolling_mean = hourly.rolling(window=window, min_periods=1).mean()
    rolling_std = hourly.rolling(window=window, min_periods=1).std()
    
    # Define Anomaly Threshold (Z-score < -2 means significantly more negative than usual)
    # We use lower bound because negative sentiment is -1.
    lower_bound = rolling_mean - 2 * rolling_std
    
    anomalies = hourly[hourly < lower_bound]
    
    print(f"Found {len(anomalies)} hourly anomalies (Crisis candidates)")
    
    # Plotting
    plt.figure(figsize=(12, 6))
    plt.plot(hourly.index, hourly, label='Hourly Sentiment', alpha=0.5, color='gray')
    plt.plot(rolling_mean.index, rolling_mean, label='24h Rolling Mean', color='blue')
    plt.fill_between(rolling_mean.index, lower_bound, rolling_mean + 2*rolling_std, color='blue', alpha=0.1)
    
    # Highlight anomalies
    plt.scatter(anomalies.index, anomalies, color='red', label='Crisis Alert (> 2σ)', zorder=5)
    
    plt.title("Crisis Detection: Hourly Sentiment Anomalies")
    plt.xlabel("Date")
    plt.ylabel("Sentiment Score (-1 to 1)")
    plt.legend()
    plt.tight_layout()
    
    out_fig = pathlib.Path(output_dir) / "crisis_detection_timeline.png"
    plt.savefig(out_fig)
    print(f"Saved visualization to {out_fig}")
    
    # Save anomaly list
    out_csv = pathlib.Path(output_dir) / "crisis_alerts.csv"
    anomalies.to_csv(out_csv)
    print(f"Saved alerts to {out_csv}")

if __name__ == "__main__":
    detect_crisis(
        "data/processed/twitter_airline_processed.parquet",
        "reports/figures"
    )
