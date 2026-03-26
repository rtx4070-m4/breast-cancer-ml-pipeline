import pandas as pd
from sklearn.feature_selection import mutual_info_classif, RFE
from sklearn.ensemble import RandomForestClassifier

def select_features(X, y):

    mi_scores = mutual_info_classif(X, y)

    mi_df = pd.DataFrame({
        "feature": X.columns,
        "score": mi_scores
    }).sort_values(by="score", ascending=False)

    top_features = mi_df["feature"].head(10).tolist()

    model = RandomForestClassifier()

    rfe = RFE(model, n_features_to_select=8)

    rfe.fit(X, y)

    rfe_features = X.columns[rfe.support_]

    return list(set(top_features).union(set(rfe_features))), mi_df
