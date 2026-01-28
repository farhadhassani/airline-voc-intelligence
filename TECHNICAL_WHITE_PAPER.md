# 📄 Technical White Paper: Airline VoC Intelligence Platform
> **Document ID**: AVI-2025-WP (V6.0)
> **Author**: **Farhad Hassani** (farhadh202@gmail.com)
> **Audience**: Staff Engineers, Research Scientists, Principal Architects

---

## 📑 1. Executive Summary & Design Philosophy
This document serves as the canonical technical reference for the Airline Voice of Customer (VoC) Intelligence System.
The system solves the **"High-Velocity Unstructured Signal"** problem.
*   **The Challenge**: Airline operational failure modes (delays, lost bags) manifest in social data *before* internal telemetry.
*   **The Solution**: A multi-stage inference pipeline transforming $T_{raw}$ (Unstructured Text) into $S_{ops}$ (Operational Signal).
*   **The Novelty**: Combining **Deterministic Heuristics** (Loyalty Filtering) with **Probabilistic Inference** (Zero-Shot & Clustering) in a Lambda Architecture.

---

## 🏛️ 2. System Architecture & Latency Budget

### 2.1 The Lambda Pattern (Batch + Serving)
The system is bifurcated to optimize for **Throughput** (Batch) and **Latency** (Serving).

```mermaid
graph LR
    subgraph "Batch Layer (Offline Inference)"
    A[Raw Stream] -->|Preprocessing (50ms)| B(Tokenization)
    B -->|Inference (200ms)| C{Transformer Models}
    C -->|Feature Store| D[(Parquet / Delta Lake)]
    end
    
    subgraph "Serving Layer (Online Viz)"
    D -->|Columnar Read (10ms)| E[Memory Cache]
    E -->|Filter/Agg (5ms)| F[Streamlit Engine]
    F -->|Render| G(Dashboard)
    end
```

### 2.2 Latency Theoretical Limits
*   **Total End-to-End Latency**: $L_{total} = L_{ingest} + L_{process} + L_{render}$
*   **Bottleneck Analysis**:
    *   $L_{process}$ (Transformers) is $O(N \cdot L^2)$ due to Self-Attention mechanism (where L is sequence length).
    *   **Optimization**: By truncating URLs and removing stopwords, we reduce $L$, delivering quadratic speedups in attention computation.

---

## 🧠 3. Theoretical Foundations: The NLP Core

### 3.1 Transformer Attention Mechanism (Zero-Shot)
The Zero-Shot capability relies on the underlying **BART-Large** architecture.
*   **Mechanism**: $Attention(Q, K, V) = \text{softmax}(\frac{QK^T}{\sqrt{d_k}})V$
    *   We construct a specific **Hypothesis Template**: *"This text is about {}."*
    *   The model calculates the Cross-Attention between the **Tweet Encodings** ($K, V$) and the **Hypothesis Encodings** ($Q$).
    *   If the "Lost Bag" hypothesis vector aligns with the "My luggage is gone" tweet vector in high-dimensional space, the dot product $QK^T$ is maximized, yielding a high probability.

### 3.2 Manifold Learning & Topology (BERTopic)
We do not use simple K-Means (Euclidean distance assumes spherical clusters). We use **UMAP + HDBScan**.
*   **UMAP (Uniform Manifold Approximation and Projection)**:
    *   Assumes data points lie on a Riemannian manifold.
    *   Constructs a fuzzy simplicial set graph to approximate the manifold's topology.
    *   Result: It preserves **Global Structure** (Topic A is far from Topic B) while compressing dimensions ($384 \to 5$).
*   **HDBScan (Hierarchical Density-Based Spatial Clustering)**:
    *   Constructs a **Minimum Spanning Tree** of the data.
    *   Identifies highly connected components that persist across varying density cuts ("Condensed Tree").
    *   *Why it matters*: It allows for "Noise" points (Gray area in dashboard). K-Means forces every outlier into a cluster, corrupting the signal. HDBScan explicitly models noise.

---

## 📉 4. Statistical Control Theory (Crisis Detection)

### 4.1 Robust Statistics
We model the sentiment time-series $X_t$.
*   **Standard approach**: $Z = \frac{X - \mu}{\sigma}$.
*   **The Risk**: If the underlying distribution is *not* Normal (e.g., Heavy Tailed), 2-Sigma covers less than 95%.
*   **Robust Check (Chebyshev's Inequality)**:
    $$ P(|X-\mu| \geq k\sigma) \leq \frac{1}{k^2} $$
    *   For $k=2$, at *minimum* 75% of data is within bounds, regardless of distribution shape.
    *   In practice, empirical evidence suggests our sentiment scores are Gaussian-Approximated, allowing the 2-Sigma (~95%) confidence usage.

---

## 👩‍💻 5. Failure Mode Effect Analysis (FMEA)

| Failure Mode | Risk Priority Number (RPN) | Mitigation Strategy |
|:---|:---|:---|
| **Concept Drift** (New slang emerges) | High | **Weekly Retraining** of UMAP/BERTopic pipeline to regenerate embedding space. |
| **Model Hallucination** (BART errors) | Medium | **Probability Thresholding**: Discard any Zero-Shot prediction with $P < 0.7$. |
| **Regex Fragility** (Typo in "Platnum") | Low | **Fuzzy Matching**: Implement Levenshtein Distance for loyalty tier extraction (Future Scope). |
| **Data Pipeline Lag** | Critical | **Dead Man's Switch**: If `tweet_created.max()` is > 1 hour old, Dashboard triggers "Stale Data" warning. |

---

## 🛡️ 6. Productionization & Privacy (GDPR)

### 6.1 PII Governance
*   **Policy**: "Privacy by Design".
*   **Implementation**:
    *   **Data Minimization**: We only store `text`, `timestamp`, `sentiment`. User IDs are hashed if not needed for Loyalty callbacks.
    *   **TTL (Time To Live)**: Raw Parquet files have a 30-day retention policy to comply with "Right to be Forgotten".

### 6.2 Microservices Deployment Spec
*   **Container 1 (Ingest)**: Python 3.9 Slim + `confluent-kafka` consumer. Pushes to S3.
*   **Container 2 (Inference)**: GPU-Enabled (NVIDIA T4). Runs BART/BERTopic batch jobs.
*   **Container 3 (App)**: CPU-Optimized (Streamlit). High RAM for caching.
*   **Orchestrator**: Airflow DAGs to trigger training/inference schedules.

---

## 🏁 7. Conclusion: The "State of the Art"
This system represents a mature application of **Applied AI**.
It moves beyond simple "scripting" into:
1.  **Probabilistic Engineering** (Managing uncertainty in NLI outputs).
2.  **Topological Data Analysis** (Understanding the manifold of customer language).
3.  **Modern Data Ops** (Lambda Architecture features).

It serves as a scalable template for any enterprise NLP capability.
