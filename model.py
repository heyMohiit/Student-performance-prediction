import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

from data_loader import FEATURE_COLS, TARGET_COL, CLASSES

RANDOM_STATE = 42
MODEL_FILENAME = "student_performance_model.pkl"


def _label_encoder() -> LabelEncoder:
    le = LabelEncoder()
    le.fit(CLASSES)
    return le


def train_and_save(df: pd.DataFrame, model_path: str) -> dict:
    X = df[FEATURE_COLS].values
    le = _label_encoder()
    y = le.transform(df[TARGET_COL].values)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    feature_importance = dict(zip(FEATURE_COLS, clf.feature_importances_.tolist()))

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=list(range(len(CLASSES)))).tolist(),
        "classes": [le.inverse_transform([i])[0] for i in range(len(CLASSES))],
    }

    bundle = {"clf": clf, "le": le, "feature_importance": feature_importance, "metrics": metrics}
    joblib.dump(bundle, model_path)
    return bundle


def load_model(model_path: str) -> dict:
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file '{model_path}' not found. "
            "Run: python3 -c \"from model import train_and_save; from data_loader import load_dataset; "
            "train_and_save(load_dataset('student_performance.csv'), 'student_performance_model.pkl')\""
        )
    try:
        bundle = joblib.load(model_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to load model from '{model_path}': {exc}")

    required_keys = {"clf", "le", "feature_importance", "metrics"}
    missing = required_keys - set(bundle.keys())
    if missing:
        raise RuntimeError(f"Corrupted model bundle — missing keys: {missing}")

    return bundle
