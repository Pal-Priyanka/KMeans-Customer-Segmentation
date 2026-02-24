# K-Means Customer Segmentation

## Overview
A machine learning project that segments mall customers into distinct behavioral groups using K-Means Clustering, with optimal cluster selection via the Elbow Method and rich visualizations — built with Python, Pandas, Scikit-learn, and Seaborn.

## Technologies Used
- Python 3.x
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Features
- Full EDA with missing value analysis and feature inspection
- Feature scaling using StandardScaler for fair distance-based clustering
- Optimal cluster count determined via the Elbow Method (K=1 to 10)
- K-Means model trained with reproducible random state
- Human-readable cluster profiling with business insights
- 6+ labeled, publication-quality visualizations saved to /screenshots

## How to Run
1. Clone the repo
2. Install requirements: `pip install -r requirements.txt`
3. Run: `python main.py`

## Results
Optimal K=4 was chosen based on the Elbow Method.
- Cluster 0: Low Spenders (Senior)
- Cluster 1: Average Spenders
- Cluster 2: Low Spenders (Young)
- Cluster 3: High Spenders (Senior)

**Business Recommendation:** Target Cluster 3 (High Spenders) for premium marketing campaigns.

## Future Improvements
- Compare with DBSCAN and Hierarchical Clustering
- Deploy as an interactive Streamlit dashboard
- Add RFM (Recency, Frequency, Monetary) feature engineering
- Use silhouette score for additional cluster validation
