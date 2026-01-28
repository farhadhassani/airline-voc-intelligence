"""Download Twitter airline sentiment dataset from HuggingFace and save as parquet."""
from datasets import load_dataset
import pandas as pd
import pathlib

def main():
    HF_DATASET = "osanseviero/twitter-airline-sentiment"
    ds = load_dataset(HF_DATASET)
    
    out = pathlib.Path("data/raw/twitter")
    out.mkdir(parents=True, exist_ok=True)
    
    for split in ds:
        df = pd.DataFrame(ds[split])
        df.to_parquet(out / f"twitter_airline_{split}.parquet", index=False)
    
    print("Saved:", sorted([p.name for p in out.glob("*.parquet")]))

if __name__ == "__main__":
    main()
