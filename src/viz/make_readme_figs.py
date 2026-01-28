"""Generate README-ready figures: sentiment class balance and top negative reasons."""
import pathlib
import pandas as pd
import matplotlib.pyplot as plt

# Set professional styling
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.edgecolor': '#333333',
    'axes.labelcolor': '#333333',
    'xtick.color': '#333333',
    'ytick.color': '#333333',
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
})

# Create figure output directory
FIG = pathlib.Path("reports/figures")
FIG.mkdir(parents=True, exist_ok=True)

# Load training data
train = pd.read_parquet("data/raw/twitter/twitter_airline_train.parquet")

# --- Figure 1: Sentiment Balance ---
fig, ax = plt.subplots(figsize=(8, 5))
sentiment_counts = train["airline_sentiment"].value_counts()
colors = {'negative': '#E74C3C', 'neutral': '#95A5A6', 'positive': '#27AE60'}
bar_colors = [colors.get(s, '#3498DB') for s in sentiment_counts.index]

bars = ax.bar(sentiment_counts.index, sentiment_counts.values, color=bar_colors, edgecolor='white', linewidth=1.5)

# Add value labels on bars
for bar, val in zip(bars, sentiment_counts.values):
    ax.annotate(f'{val:,}', 
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 5), textcoords='offset points',
                ha='center', va='bottom', fontweight='bold', fontsize=11)

ax.set_title("Twitter Airline Sentiment: Class Distribution (Train Set)", fontweight='bold', pad=15)
ax.set_xlabel("Sentiment", fontweight='bold')
ax.set_ylabel("Count", fontweight='bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(FIG / "sentiment_balance.png", dpi=200, bbox_inches='tight')
plt.close()
print(f"Saved: {FIG / 'sentiment_balance.png'}")

# --- Figure 2: Top Negative Reasons ---
if "negativereason" in train.columns:
    neg = train.loc[train["airline_sentiment"].astype(str).str.lower() == "negative", "negativereason"].dropna()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    reason_counts = neg.value_counts().head(15).sort_values()
    
    # Color gradient for horizontal bars
    cmap = plt.cm.Reds
    colors = [cmap(0.3 + 0.5 * (i / len(reason_counts))) for i in range(len(reason_counts))]
    
    bars = ax.barh(reason_counts.index, reason_counts.values, color=colors, edgecolor='white', linewidth=1)
    
    # Add value labels
    for bar, val in zip(bars, reason_counts.values):
        ax.annotate(f'{val:,}', 
                    xy=(bar.get_width(), bar.get_y() + bar.get_height() / 2),
                    xytext=(5, 0), textcoords='offset points',
                    ha='left', va='center', fontsize=9)
    
    ax.set_title("Top Complaint Reasons (Twitter, Negative Sentiment)", fontweight='bold', pad=15)
    ax.set_xlabel("Count", fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(FIG / "top_negative_reasons.png", dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved: {FIG / 'top_negative_reasons.png'}")

print(f"\nAll figures written to {FIG}")
