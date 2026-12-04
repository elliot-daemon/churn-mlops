"""Churn project: data preparation, training, evaluation, saving, prediction."""

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/churn.csv"
MODEL_PATH = "model.joblib"
TARGET = "Churn"


def prepare_data(path=DATA_PATH):
    """Load the CSV, clean it, and split into train/test."""
    df = pd.read_csv(path)
    df = df.drop(columns=["customerID"])

    # TotalCharges has blank strings: convert to numbers, fill gaps with median
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    y = (df[TARGET] == "Yes").astype(int)  # Yes -> 1, No -> 0
    X = df.drop(columns=[TARGET])
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def build_pipeline(X):
    """Preprocessing (scale numbers, one-hot encode text) + model in one object."""
    numeric = X.select_dtypes(include="number").columns
    categorical = X.select_dtypes(exclude="number").columns
    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def train_model(X_train, y_train):
    """Fit the full pipeline on the training data."""
    pipe = build_pipeline(X_train)
    pipe.fit(X_train, y_train)
    return pipe


def save_model(model, path=MODEL_PATH):
    """Save the trained pipeline (preprocessing included) to disk."""
    joblib.dump(model, path)
    print(f"Model saved to {path}")


def load_model(path=MODEL_PATH):
    """Load a previously saved pipeline."""
    return joblib.load(path)


def evaluate_model(model, X_test, y_test):
    """Print and return the main metrics on data the model has never seen."""
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    print("Confusion matrix:")
    print(confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, target_names=["No churn", "Churn"]))
    print(f"Accuracy: {acc:.3f} | F1: {f1:.3f}")
    return {"accuracy": acc, "f1": f1}


def predict(model, X):
    """Return the churn probability (0 to 1) for each row of X."""
    return model.predict_proba(X)[:, 1]
