import numpy as np

def engineer_features(df):

    df["area_perimeter_ratio"] = df["mean area"] / df["mean perimeter"]

    df["radius_texture_interaction"] = df["mean radius"] * df["mean texture"]

    df["log_area"] = np.log1p(df["mean area"])

    return df
