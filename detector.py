import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest


def train_detector(df, features, contamination=0.1):
    model = IsolationForest(n_estimators=100, contamination=contamination, random_state=42)
    model.fit(df[features])
    return model


def predict_anomalies(model, df, features):
    df['anomaly'] = model.predict(df[features])
    df['anomaly_score'] = model.decision_function(df[features])
    return df


def get_anomaly_summary(df):
    total = len(df)
    anomaly_count = (df['anomaly'] == -1).sum()
    return {
        'total_points': total,
        'anomaly_count': anomaly_count,
        'anomaly_percentage': round(anomaly_count / total * 100, 2)
    }


if __name__ == "__main__":
    np.random.seed(42)
    normal_data = np.random.normal(loc=50, scale=5, size=(100, 2))
    outliers = np.full((5, 2), 500)
    test_data = pd.DataFrame(
        np.vstack([normal_data, outliers]),
        columns=["feature1", "feature2"]
    )

    features = ["feature1", "feature2"]

    model = train_detector(test_data, features)
    test_data = predict_anomalies(model, test_data, features)
    summary = get_anomaly_summary(test_data)

    print("Summary:", summary)
    print("\nOutlier rows (last 5):")
    print(test_data.tail(5)[["feature1", "feature2", "anomaly", "anomaly_score"]])
