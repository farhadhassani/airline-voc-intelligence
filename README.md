# ✈️ Customer & Loyalty Intelligence Platform (VoC)

> **Final Technical Report & User Manual**
> *Created by the "Team of 5" Expert Squad*

---

## 1. Project Overview
This project upgrades a standard Voice of Customer (VoC) pipeline into an **Advanced Operational Intelligence System**. Instead of simple sentiment scores, we deployed a "Command Center" that detects real-time crises, identifies high-value loyalty risks, and maps semantic complaint topics.

**Key Capabilities:**
*   **🚨 Crisis Pulse**: Hourly anomaly detection for sudden negative spikes.
*   **💎 Loyalty Watch**: Prioritizes complaints from "Platinum/Gold" flyers.
*   **🌌 Topic Galaxy**: Unsupervised discovery of viral themes (e.g., "JetBlue Fleet on Fleek").
*   **🧠 Zero-Shot tagging**: Granular classification (e.g., "Lost Bag" vs "Staff") without training labels.

---

## 2. Data Profile & Inputs

| Source | Details | Size | Key Columns |
|--------|---------|------|-------------|
| **Twitter Sentiment** | Core Training Data (Feb 2015) | **14,640** rows | `text`, `airline_sentiment`, `airline`, `tweet_created` |
| **DOT Consumer Data** | Benchmarking Statistics (2024) | **73,269** reports | Aggregate totals for US Airlines (PDF Source) |

**Input Schema:**
- `text`: Raw user content (e.g., "@United lost my bag again!")
- `airline_sentiment`: Ground truth label (positive/neutral/negative)
- `tweet_created`: Timestamp for time-series analysis

---

## 3. Methodology & Architecture

### 3.1 Preprocessing & Feature Engineering
*   **File**: `src/features/preprocess.py`
*   **Text Cleaning**: Normalized whitespace, handled URLs/Mentions to prepare for Transformer ingestion.
*   **Loyalty Extraction (Novelty)**:
    *   *Why?* Not all complaints are equal. A "Platinum" member churn is 100x costlier.
    *   *How?* Contextual Regex pipeline identifying terms like "Gold Member", "1K Status", "Million Miler" within user bios and tweet text.
    *   *Outcome*: Identified ~50 high-value risk events in the dataset.

### 3.2 Modeling Strategy

#### A. Zero-Shot Classification (Phase 1)
*   **Model**: `facebook/bart-large-mnli` (BART Large)
*   **Rationale**: We needed granular operational tags (e.g., "Baggage" vs "Cancellations") but had no labeled training data for them. Zero-Shot inference allows us to query the model with arbitrary labels.
*   **Candidate Labels**: `Flight Delay`, `Lost Luggage`, `Customer Service`, `Refund`, etc.
*   **Confidence**: High (>0.5) for clear operational complaints.

#### B. Topic Modeling (Phase 2)
*   **Model**: **BERTopic** (Sentence-BERT + UMAP + HDBScan)
*   **Rationale**: Traditional LDA is too "bag-of-words". BERTopic uses semantic embeddings to find "dense clusters" of meaning.
*   **Result**: Discovered coherent topics like *Topic 1* ("JetBlue viral campaign") and *Topic 0* ("United/USAirways Delays").

#### C. Crisis Detection (Phase 2)
*   **Algorithm**: **Rolling Z-Score Anomaly Detector**
*   **Logic**:
    1.  Resample sentiment to **Hourly ('h')** frequency.
    2.  Calculate **24-hour Rolling Mean ($\mu$)** and **Standard Deviation ($\sigma$)**.
    3.  **Trigger**: If Sentiment $< \mu - 2\sigma$ (Statistically significant drop).
*   **Output**: flagged **6 Critical Events** in the dataset timeline.

---

## 4. Evaluation & Results

### 📉 Crisis Detection Timeline
The system successfully identified a major operational collapse around **Feb 22, 2015**.
![Crisis Timeline](reports/figures/crisis_detection_timeline.png)

### 📊 Sentiment Balance
The foundational class imbalance drives the need for "Crisis" detection (since baseline is already negative).
![Sentiment Balance](reports/figures/sentiment_balance.png)

---

## 5. The Command Center (API/App)

The **Streamlit Dashboard** (`src/app/dashboard.py`) is the user-facing deliverable. It aggregates all intelligence layers into a single pane of glass.

### How to Run
```bash
.venv\Scripts\activate
streamlit run src/app/dashboard.py
```
*Access at: http://localhost:8501*

### Dashboard Tabs
1.  **🚨 Live Pulse (Crisis)**
    *   *Crisis Detected*: Feb 22, 2015.
    ![Crisis](reports/figures/dashboard_pulse.png)
2.  **💎 Loyalty Watch**
    *   *High Value*: Filtering for Platinum/1K flyers.
    ![Loyalty](reports/figures/dashboard_loyalty.png)
3.  **🌌 Topic Galaxy / Zero-Shot**
    *   *Granular Tags*: Zero-Shot transformer classifying "Refunds" vs "Bag Issues".
    ![ZeroShot](reports/figures/dashboard_zeroshot.png)

---

## 📂 Project Structure
```
airline-voc-nlp/
├── data/
│   ├── raw/            # Original Twitter & DOT files
│   └── processed/      # Parquet files (cleaned, zero-shot, topics)
├── src/
│   ├── features/       # Preprocessing & Loyalty Logit
│   ├── models/         # BART & BERTopic pipelines
│   ├── analysis/       # Crisis Detection algorithms
│   └── app/            # Streamlit Dashboard code
├── reports/
│   ├── figures/        # Generated Plots & HTML charts
│   └── project_outcome.md # Scientific Outcome Report
└── README.md           # This File
```
