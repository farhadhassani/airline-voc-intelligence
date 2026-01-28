# ✈️ Project Outcome: Airline Intelligence Upgrade

**Status**: ✅ Mission Accomplished
**Team**: "The Squad" (NLP, Domain, Product, MLOps, Viz)

## 🔬 Scientific Achievements

### 1. NLP Architecture Shift
Moved from naive sentiment analysis to **Semantic Intelligence**:
-   **Zero-Shot Transformer**: Deployed `facebook/bart-large-mnli`. Successfully mapped generic "negative" tweets to operational categories like *Flight Attendant Complaints* (Score > 0.9 confidence).
-   **Topic Modeling**: Implemented **BERTopic** (UMAP + HDBScan). Discovered latent viral clusters (e.g., "JetBlue on fleek" campaign) that traditional LDA missed.

### 2. Domain Feature Extraction
-   implemented **High-Value Loyalty Detection**.
-   **Results**: Identified specific "Platinum", "1K", and "Silver" status members complaining about service.
-   **Impact**: Enables "Weighted Churn Prediction" — prioritizing 1 Platinum complaint over 100 anonymous ones.

### 3. Crisis Detection Algorithm
-   Developed a **Rolling Z-Score Anomaly Detector**.
-   **Threshold**: $\mu - 2\sigma$ (Negative Sentiment Spike).
-   **Findings**: Detected **6 Critical Hourly Events** where negative sentiment statistically deviated from the baseline.

## 🖥️ The Command Center (Deliverable)

The **Streamlit Dashboard** (`src/app/dashboard.py`) aggregates these insights into three operational views:
1.  **🚨 Live Pulse**: Real-time timeline of sentiment with red "Crisis Markers".
2.  **💎 Loyalty Watch**: filtered feed of high-status customer complaints.
3.  **🌌 Topic Galaxy**: Interactive visualization of the 15+ semantic clusters driving volume.

## 📂 Artifacts
1.  **Code**: `src/features`, `src/models`, `src/app`
2.  **Processed Data**: `data/processed/` (Parquet)
3.  **Visualization**: `reports/figures/` (Interactive HTML & PNGs)

---
*Signed, Dr. Elena & Capt. Marcus*
