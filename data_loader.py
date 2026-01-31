import numpy as np


def preprocess(df, features):
    df_cleaned = df.dropna(subset=features, how='any')
    return df_cleaned


def get_numeric_columns(df):
    numeric_cols_list = df.select_dtypes(include=[np.number]).columns.tolist()
    return numeric_cols_list
