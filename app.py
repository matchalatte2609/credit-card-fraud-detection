import streamlit as st
import pandas as pd
import plotly.express as px
from detector import train_detector, predict_anomalies, get_anomaly_summary
from data_loader import preprocess, get_numeric_columns

# --- Section A: Dashboard UI ---
st.set_page_config(page_title="Anomaly Detection Dashboard", layout="wide")

st.title("Anomaly Detection Dashboard")
st.markdown("Upload a CSV with numeric data to detect anomalies using **Isolation Forest**.")

# --- Section B: Data Upload ---
uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("Data Preview")
    st.dataframe(df.head())

    # --- Section C: Feature Selection ---
    numeric_cols = get_numeric_columns(df)
    selected_features = st.multiselect(
        "Select features to analyze (at least 2):",
        numeric_cols,
        default=numeric_cols[:3]
    )

    if len(selected_features) < 2:
        st.warning("Please select at least 2 features.")
    else:
        # --- Section D: Model Controls ---
        contamination = st.slider(
            "Contamination (expected % of anomalies)",
            min_value=0.01, max_value=0.5, value=0.1, step=0.01
        )

        if st.button("Run Detection"):
            df_clean = preprocess(df, selected_features)

            with st.spinner("Training model..."):
                model = train_detector(df_clean, selected_features, contamination)
                df_result = predict_anomalies(model, df_clean, selected_features)
                summary = get_anomaly_summary(df_result)

            # --- Section E: Results ---
            st.subheader("Results")
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Points", summary['total_points'])
            col2.metric("Anomalies Found", summary['anomaly_count'])
            col3.metric("Anomaly %", f"{summary['anomaly_percentage']}%")

            # --- Section F: Visualizations ---
            # Scatter plot: first two selected features, colored by anomaly
            df_result['anomaly_label'] = df_result['anomaly'].map({1: 'Normal', -1: 'Anomaly'})

            fig_scatter = px.scatter(
                df_result,
                x=selected_features[0],
                y=selected_features[1],
                color='anomaly_label',
                color_discrete_map={'Normal': 'blue', 'Anomaly': 'red'},
                title=f"{selected_features[0]} vs {selected_features[1]}",
                opacity=0.6
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

            # Anomaly score distribution
            fig_hist = px.histogram(
                df_result,
                x='anomaly_score',
                nbins=50,
                title="Anomaly Score Distribution",
                color='anomaly_label',
                color_discrete_map={'Normal': 'blue', 'Anomaly': 'red'}
            )
            st.plotly_chart(fig_hist, use_container_width=True)

            # --- Section G: Export ---
            csv = df_result.to_csv(index=False)
            st.download_button(
                "Download Results as CSV",
                csv,
                "anomaly_results.csv",
                "text/csv"
            )
