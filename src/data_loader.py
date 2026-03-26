import pandas as pd
from sklearn.datasets import load_breast_cancer

def load_dataset(save_path="data/dataset.csv"):
    data = load_breast_cancer()

    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target

    df.to_csv(save_path, index=False)

    return df
