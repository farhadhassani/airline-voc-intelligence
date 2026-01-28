"""
Topic Modeling Module using BERTopic.
Identifies latent semantic topics in tweet text.
"""
import pandas as pd
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer
import argparse
import pathlib

def run_topic_model(input_path: str, output_path: str, n_tweets: int = None):
    print(f"Loading data from {input_path}")
    df = pd.read_parquet(input_path)
    
    if n_tweets:
        print(f"Sampling {n_tweets} tweets...")
        df = df.sample(n=min(len(df), n_tweets), random_state=42).reset_index(drop=True)
    
    docs = df['clean_text'].fillna("").tolist()
    # Remove very short tweets
    docs = [d for d in docs if len(d.split()) > 3]
    
    print(f"Training BERTopic on {len(docs)} documents...")
    
    # Use standard english stopwords
    vectorizer_model = CountVectorizer(stop_words="english")
    
    # Initialize BERTopic
    # min_topic_size=10 ensures we get decent clusters
    topic_model = BERTopic(
        vectorizer_model=vectorizer_model,
        language="english", 
        calculate_probabilities=False, 
        verbose=True,
        min_topic_size=10
    )
    
    topics, probs = topic_model.fit_transform(docs)
    
    # Get Topic Info
    freq = topic_model.get_topic_info()
    print("\nTop 5 Topics Discovered:")
    print(freq.head(10))
    
    # Save Model (optional, can be large)
    # topic_model.save("models/bertopic_airline")
    
    # Save results to dataframe
    # We need to map back to original indices carefully if we dropped short tweets
    # But for simplicity in this scalable script, let's just output the topic info table
    # and maybe a 'representative docs' table
    
    print(f"Saving topic summary to {output_path}")
    freq.to_csv(output_path, index=False)
    
    # Also safe visualization if possible
    try:
        fig = topic_model.visualize_barchart(top_n_topics=10)
        fig.write_html("reports/figures/topic_barchart.html")
        print("Saved topic barchart to reports/figures/topic_barchart.html")
    except Exception as e:
        print(f"Could not save visualization: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=1000, help="Number of tweets to sample for speed")
    args = parser.parse_args()
    
    run_topic_model(
        "data/processed/twitter_airline_processed.parquet",
        "data/processed/topic_summary.csv",
        n_tweets=args.sample
    )
