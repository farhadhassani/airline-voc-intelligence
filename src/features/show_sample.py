import pandas as pd
import pathlib

def show_intelligence_sample():
    path = "data/processed/twitter_airline_zeroshot.parquet"
    print(f"Loading {path}...")
    df = pd.read_parquet(path)
    
    # Filter for interesting rows: either high confidence category OR loyalty status found
    # (Note: sample was random so loyalty might be sparse, let's just show top category hits)
    
    # Show top 5 "Customer Service"
    print("\n### 🤖 AI Classification Examples (Customer Service)")
    cols = ['text', 'predicted_category', 'category_score']
    print(df[df['predicted_category']=='Customer Service'][cols].head(3).to_markdown(index=False))
    
    print("\n### ✈️ Operations Examples (Delays/Cancellations)")
    ops = df[df['predicted_category'].isin(['Flight Delay', 'Cancelled Flight'])][cols].head(3)
    print(ops.to_markdown(index=False))

    # Check for loyalty in full processed if not in zero shot sample
    full_path = "data/processed/twitter_airline_processed.parquet"
    df_full = pd.read_parquet(full_path)
    loyalty = df_full[df_full['loyalty_status'].notna()]
    if not loyalty.empty:
        print("\n### 💎 High-Value Loyalty Signals Detected")
        print(loyalty[['text', 'loyalty_status']].head(5).to_markdown(index=False))

if __name__ == "__main__":
    show_intelligence_sample()
