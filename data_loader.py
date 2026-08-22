import os
import numpy as np
import pandas as pd

FEATURE_COLS = [
    "attendance_percentage",
    "previous_marks_percentage",
    "assignment_score_percentage",
    "study_hours_per_day",
    "internal_marks_percentage",
]
TARGET_COL = "performance_level"
CLASSES = ["LOW", "MEDIUM", "HIGH"]

FEATURE_RANGES = {
    "attendance_percentage": (0.0, 100.0),
    "previous_marks_percentage": (0.0, 100.0),
    "assignment_score_percentage": (0.0, 100.0),
    "study_hours_per_day": (0.0, 24.0),
    "internal_marks_percentage": (0.0, 100.0),
}


def _generate_synthetic_dataset(n: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    attendance = rng.uniform(40, 100, n)
    previous_marks = rng.uniform(30, 100, n)
    assignment_score = rng.uniform(30, 100, n)
    study_hours = rng.uniform(0.5, 10.0, n)
    internal_marks = rng.uniform(30, 100, n)

    composite = (
        0.25 * attendance
        + 0.30 * previous_marks
        + 0.15 * assignment_score
        + 0.15 * np.clip(study_hours * 10, 0, 100)
        + 0.15 * internal_marks
        + rng.normal(0, 4, n)
    )

    p33, p66 = np.percentile(composite, [33, 66])
    labels = np.where(composite <= p33, "LOW", np.where(composite <= p66, "MEDIUM", "HIGH"))

    return pd.DataFrame({
        "attendance_percentage": np.round(attendance, 1),
        "previous_marks_percentage": np.round(previous_marks, 1),
        "assignment_score_percentage": np.round(assignment_score, 1),
        "study_hours_per_day": np.round(study_hours, 1),
        "internal_marks_percentage": np.round(internal_marks, 1),
        TARGET_COL: labels,
    })


def load_dataset(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        df = _generate_synthetic_dataset()
        df.to_csv(path, index=False)
        return df

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV at {path}: {exc}")

    _validate_dataset(df, path)
    return df


def _validate_dataset(df: pd.DataFrame, path: str) -> None:
    if df.empty:
        raise ValueError(f"Dataset at {path} is empty.")

    missing_cols = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    for col in FEATURE_COLS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"Column '{col}' must be numeric.")

    null_counts = df[FEATURE_COLS].isnull().sum()
    if null_counts.any():
        raise ValueError(f"Missing values found: {null_counts[null_counts > 0].to_dict()}")

    for col, (lo, hi) in FEATURE_RANGES.items():
        out = df[(df[col] < lo) | (df[col] > hi)]
        if not out.empty:
            raise ValueError(f"Column '{col}' has {len(out)} values outside [{lo}, {hi}].")

    unknown_classes = set(df[TARGET_COL].dropna().unique()) - set(CLASSES)
    if unknown_classes:
        raise ValueError(f"Unknown target labels: {unknown_classes}")

    if df[TARGET_COL].isnull().any():
        raise ValueError("Target column contains missing values.")
