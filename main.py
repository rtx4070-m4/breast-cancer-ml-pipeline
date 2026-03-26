from src.data_loader import load_dataset
from src.feature_engineering import engineer_features
from src.feature_selection import select_features
from src.model_training import train_model
from src.evaluation import evaluate_model

def main():

    df = load_dataset()

    df = engineer_features(df)

    X = df.drop("target", axis=1)
    y = df["target"]

    selected_features, mi_scores = select_features(X, y)

    X = X[selected_features]

    model, X_train, X_test, y_train, y_test = train_model(X, y)

    metrics = evaluate_model(model, X_test, y_test)

    print(metrics)

if __name__ == "__main__":
    main()
