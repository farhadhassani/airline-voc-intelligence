"""
Zero-Shot Classification Module.
Uses BART-Large-MNLI to classify tweets into operational categories 
(e.g., 'Lost Bag', 'Tarmac Delay') without training data.
"""
import pandas as pd
import torch
from transformers import pipeline
import argparse
import pathlib

def run_zero_shot(input_path: str, output_path: str, sample_size: int = 100):
    print(f"Loading data from {input_path}")
    df = pd.read_parquet(input_path)
    
    # Filter for negative tweets primarily (most valuable for categorization)
    # But for demo, let's take a mix or just the sample.
    df_sample = df.sample(n=min(len(df), sample_size), random_state=42).copy()
    print(f"Processing sample of {len(df_sample)} tweets...")
    
    # Candidate Labels (Operational Tags)
    candidate_labels = [
        "Flight Delay", 
        "Cancelled Flight", 
        "Lost Luggage", 
        "Customer Service", 
        "Booking Issue", 
        "In-flight Meals", 
        "Seat Comfort",
        "Loyalty Program", 
        "Refund"
    ]
    
    print("Loading Zero-Shot Pipeline (facebook/bart-large-mnli)...")
    device = 0 if torch.cuda.is_available() else -1
    classifier = pipeline("zero-shot-classification", 
                          model="facebook/bart-large-mnli", 
                          device=device)
    
    # Inference
    print("Running inference...")
    results = []
    for text in df_sample['clean_text']:
        # classify
        output = classifier(text, candidate_labels, multi_label=False)
        results.append({
            'label': output['labels'][0],
            'score': output['scores'][0]
        })
        
    # Merge results
    df_sample['predicted_category'] = [r['label'] for r in results]
    df_sample['category_score'] = [r['score'] for r in results]
    
    print("\nTop Predicted Categories:")
    print(df_sample['predicted_category'].value_counts())
    
    print(f"Saving predictions to {output_path}")
    df_sample.to_parquet(output_path, index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=50, help="Number of tweets to process (default 50 for speed)")
    args = parser.parse_args()
    
    run_zero_shot(
        "data/processed/twitter_airline_processed.parquet",
        "data/processed/twitter_airline_zeroshot.parquet",
        sample_size=args.sample
    )
