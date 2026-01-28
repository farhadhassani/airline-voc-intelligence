"""
Streamlit Command Center Dashboard.
Visualizes Crisis Alerts, Loyalty Risks, and Topic Clusters.
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pathlib

# --- Config ---
st.set_page_config(page_title="Airline VoC Command Center", layout="wide", page_icon="✈️")

# --- Load Data ---
@st.cache_data
def load_data():
    base_path = pathlib.Path("data/processed")
    
    # 1. Main Tweets (with Loyalty)
    df_tweets = pd.read_parquet(base_path / "twitter_airline_processed.parquet")
    
    # 2. Zero-Shot Predictions (Sample)
    # Check if exists (it was a sample)
    zs_path = base_path / "twitter_airline_zeroshot.parquet"
    if zs_path.exists():
        df_zeroshot = pd.read_parquet(zs_path)
    else:
        df_zeroshot = pd.DataFrame()
        
    # 3. Topics
    topic_path = base_path / "topic_summary.csv"
    if topic_path.exists():
        df_topics = pd.read_csv(topic_path)
    else:
        df_topics = pd.DataFrame()
        
    # 4. Crisis Alerts
    alerts_path = pathlib.Path("reports/figures/crisis_alerts.csv")
    if alerts_path.exists():
        df_alerts = pd.read_csv(alerts_path)
    else:
        df_alerts = pd.DataFrame()
        
    return df_tweets, df_zeroshot, df_topics, df_alerts

df_tweets, df_zeroshot, df_topics, df_alerts = load_data()

# --- Sidebar ---
st.sidebar.title("✈️ VoC Intelligence")
st.sidebar.info("Real-time Voice of Customer Analytics")
airline_filter = st.sidebar.multiselect(
    "Filter Airline", 
    options=df_tweets['airline'].unique(),
    default=df_tweets['airline'].unique()
)

# Apply filter
df_filtered = df_tweets[df_tweets['airline'].isin(airline_filter)]

# --- Main Dashboard ---
st.title("Command Center: Airline Intelligence")

tab1, tab2, tab3 = st.tabs(["🚨 Live Pulse (Crisis)", "💎 Loyalty Watch", "🌌 Topic Galaxy"])

# === TAB 1: CRISIS PULSE ===
with tab1:
    st.header("Real-Time Sentiment Anomaly Detection")
    
    # Hourly aggregate
    df_filtered['tweet_created'] = pd.to_datetime(df_filtered['tweet_created'])
    sentiment_map = {'negative': -1, 'neutral': 0, 'positive': 1}
    df_filtered['score'] = df_filtered['airline_sentiment'].map(sentiment_map)
    hourly = df_filtered.set_index('tweet_created').resample('h')['score'].mean().reset_index()
    
    # Rolling stats
    window = 24
    hourly['rolling_mean'] = hourly['score'].rolling(window, min_periods=1).mean()
    hourly['lower_bound'] = hourly['rolling_mean'] - 2 * hourly['score'].rolling(window, min_periods=1).std()
    
    # Plot
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hourly['tweet_created'], y=hourly['score'], mode='lines', name='Hourly Sentiment', line=dict(color='gray', width=1)))
    fig.add_trace(go.Scatter(x=hourly['tweet_created'], y=hourly['rolling_mean'], mode='lines', name='24h Trend', line=dict(color='blue', width=2)))
    fig.add_trace(go.Scatter(x=hourly['tweet_created'], y=hourly['lower_bound'], mode='lines', name='Crisis Threshold (-2σ)', line=dict(color='red', dash='dash')))
    
    # Add anomalies
    anomalies = hourly[hourly['score'] < hourly['lower_bound']]
    fig.add_trace(go.Scatter(x=anomalies['tweet_created'], y=anomalies['score'], mode='markers', name='CRISIS ALERT', marker=dict(color='red', size=10, symbol='x')))
    
    fig.update_layout(height=500, title="Sentiment Pulse & Crisis Alerts")
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Recent Crisis Alerts")
    st.dataframe(anomalies.sort_values('tweet_created', ascending=False).head(10))

# === TAB 2: LOYALTY WATCH ===
with tab2:
    st.header("High-Value Customer Risks")
    
    df_loyalty = df_filtered[df_filtered['loyalty_status'].notna()]
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Elite Fliers Detected", len(df_loyalty))
    with col2:
        if not df_loyalty.empty:
            top_status = df_loyalty['loyalty_status'].mode()[0]
            st.metric("Most Common Status", top_status)
    
    if not df_loyalty.empty:
        st.subheader("Elite Complaints")
        for i, row in df_loyalty.head(10).iterrows():
            with st.expander(f"{row['loyalty_status']} | @{row['name']} ({row['airline']})"):
                st.write(f"**Sentiment**: {row['airline_sentiment']}")
                st.write(f"**Tweet**: {row['clean_text']}")
                st.write(f"**Date**: {row['tweet_created']}")
    else:
        st.info("No loyalty status detected in current selection.")

# === TAB 3: TOPIC GALAXY ===
with tab3:
    st.header("Emerging Complaint Themes (BERTopic)")
    
    if not df_topics.empty:
        # Visualize topics size
        fig_topics = px.bar(
            df_topics.head(15), 
            x='Count', 
            y='Name', 
            orientation='h',
            title="Top 15 Semantic Clusters",
            hover_data=['Representation'],
            color='Count'
        )
        fig_topics.update_layout(yaxis={'categoryorder':'total ascending'}, height=600)
        st.plotly_chart(fig_topics, use_container_width=True)
        
        st.subheader("Topic Details")
        st.dataframe(df_topics[['Topic', 'Count', 'Name', 'Representation']])
    else:
        st.warning("Topic model data not found. Run 'python src/models/topic_model.py' first.")
    
    if not df_zeroshot.empty:
        st.markdown("---")
        st.header("Zero-Shot Classification (Sample)")
        st.subheader("Operational Categories Breakdown")
        cat_counts = df_zeroshot['predicted_category'].value_counts().reset_index()
        cat_counts.columns = ['Category', 'Count']
        fig_zs = px.pie(cat_counts, values='Count', names='Category', title="Issue Types (Zero-Shot Sample)")
        st.plotly_chart(fig_zs, use_container_width=True)
