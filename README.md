# Anomaly Detection Dashboard

## Overview
A Streamlit dashboard that detects anomalies in numeric datasets using Isolation Forest—an unsupervised ML technique used in security analytics to flag suspicious activity without labeled data.

## How It Works
**Isolation Forest** builds random decision trees that partition data. Anomalies are points that get isolated in fewer splits. Each point gets an anomaly score: more negative = more anomalous.

## Quick Start
```bash
git clone <repo-url>
cd credit-card-fraud-detection
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Features
- Upload any numeric CSV
- Select features and set contamination rate
- Interactive scatter plot and score distribution histogram
- Download results as CSV

## Screenshots

![Dashboard Upload View](screenshots/upload_view.png)
![Dashboard Results View](screenshots/results_view.png)

## The Contamination Tradeoff
The `contamination` parameter controls what percentage of data the model expects to be anomalous.

- **Too low (e.g. 0.01)**: Conservative—misses real anomalies (false negatives)
- **Too high (e.g. 0.5)**: Aggressive—flags normal data as anomalous (false positives)
- **In security**: False negatives are usually worse than false positives, because a missed breach is more costly than investigating a false alarm

## Why Anomaly Scores Matter More Than Binary Labels
The binary label (anomaly yes/no) loses information. Continuous scores let analysts **prioritize**: investigate the highest scores first. Real security teams are overwhelmed with alerts—ranking by severity is essential.

## Technical Decisions
- **Isolation Forest**: Unsupervised, fast (O(n log n)), handles high-dimensional data. No labels needed.
- **Plotly**: Interactive charts for exploring individual data points.
- **No feature scaling**: Isolation Forest is tree-based and doesn't require normalization.

## Future Improvements
- Compare with a second algorithm (Local Outlier Factor)
- Feature importance: which features contributed most to each anomaly
- Time-series visualization for timestamped data
- Mark false positives and retrain
