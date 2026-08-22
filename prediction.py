import numpy as np
from data_loader import FEATURE_COLS, CLASSES

FEATURE_LABELS = {
    "attendance_percentage": "Attendance",
    "previous_marks_percentage": "Previous Marks",
    "assignment_score_percentage": "Assignment Score",
    "study_hours_per_day": "Study Hours",
    "internal_marks_percentage": "Internal Marks",
}

FEATURE_UNITS = {
    "attendance_percentage": "%",
    "previous_marks_percentage": "%",
    "assignment_score_percentage": "%",
    "study_hours_per_day": "h/day",
    "internal_marks_percentage": "%",
}

_PERTURB_DELTA = {
    "attendance_percentage": 15.0,
    "previous_marks_percentage": 15.0,
    "assignment_score_percentage": 15.0,
    "study_hours_per_day": 2.0,
    "internal_marks_percentage": 15.0,
}

_FEATURE_MIN = {
    "attendance_percentage": 0.0,
    "previous_marks_percentage": 0.0,
    "assignment_score_percentage": 0.0,
    "study_hours_per_day": 0.0,
    "internal_marks_percentage": 0.0,
}

_FEATURE_MAX = {
    "attendance_percentage": 100.0,
    "previous_marks_percentage": 100.0,
    "assignment_score_percentage": 100.0,
    "study_hours_per_day": 24.0,
    "internal_marks_percentage": 100.0,
}

_HEALTHY_MIN = {
    "attendance_percentage": 75.0,
    "previous_marks_percentage": 65.0,
    "assignment_score_percentage": 65.0,
    "study_hours_per_day": 3.0,
    "internal_marks_percentage": 65.0,
}


def predict(bundle: dict, input_values: dict) -> dict:
    clf = bundle["clf"]
    le = bundle["le"]
    feature_importance = bundle["feature_importance"]

    X = np.array([[input_values[f] for f in FEATURE_COLS]])
    pred_encoded = clf.predict(X)[0]
    proba = clf.predict_proba(X)[0]

    predicted_class = str(le.inverse_transform([pred_encoded])[0])
    classes_list = [str(c) for c in le.classes_]
    pred_class_idx = classes_list.index(predicted_class)
    confidence = float(proba[pred_class_idx])

    local_sensitivity = _compute_local_sensitivity(clf, le, input_values, predicted_class)
    factors = _compute_factors(input_values, feature_importance, local_sensitivity, predicted_class)
    risk_level = _compute_risk(input_values, predicted_class, proba, classes_list)

    probabilities = {}
    for cls in CLASSES:
        if cls in classes_list:
            probabilities[cls] = float(proba[classes_list.index(cls)])
        else:
            probabilities[cls] = 0.0

    return {
        "performance": predicted_class,
        "confidence": confidence,
        "risk_level": risk_level,
        "factors": factors,
        "probabilities": probabilities,
    }


def _compute_local_sensitivity(clf, le, input_values: dict, predicted_class: str) -> dict:
    classes_list = [str(c) for c in le.classes_]
    pred_class_idx = classes_list.index(predicted_class)
    base_X = np.array([[input_values[f] for f in FEATURE_COLS]])

    sensitivity = {}
    for i, feat in enumerate(FEATURE_COLS):
        delta = _PERTURB_DELTA[feat]
        lo = max(_FEATURE_MIN[feat], input_values[feat] - delta)
        hi = min(_FEATURE_MAX[feat], input_values[feat] + delta)

        X_lo = base_X.copy()
        X_hi = base_X.copy()
        X_lo[0, i] = lo
        X_hi[0, i] = hi

        p_lo = float(clf.predict_proba(X_lo)[0][pred_class_idx])
        p_hi = float(clf.predict_proba(X_hi)[0][pred_class_idx])

        sensitivity[feat] = p_hi - p_lo

    return sensitivity


def _compute_factors(
    input_values: dict,
    feature_importance: dict,
    local_sensitivity: dict,
    predicted_class: str,
) -> list:
    max_sens = max(max(abs(v) for v in local_sensitivity.values()), 0.001)
    factors = []

    for feat in FEATURE_COLS:
        v = float(input_values[feat])
        sens = float(local_sensitivity[feat])
        norm_sens = sens / max_sens
        importance = float(feature_importance.get(feat, 0.0))
        below_healthy = v < _HEALTHY_MIN[feat]

        if norm_sens >= 0.5:
            impact = "Strong positive"
        elif norm_sens >= 0.15:
            impact = "Positive"
        elif norm_sens >= -0.15:
            impact = "Neutral" if below_healthy else "Moderate positive"
        elif norm_sens >= -0.5:
            impact = "Negative"
        else:
            impact = "Strong negative"

        if below_healthy and predicted_class in ("LOW", "MEDIUM") and impact in ("Positive", "Moderate positive"):
            impact = "Neutral"

        display_value = f"{v:.1f}%" if feat != "study_hours_per_day" else f"{v:.1f}h"
        bar_pct = max(5, min(100, int((norm_sens + 1.0) / 2.0 * 100)))

        factors.append({
            "feature": feat,
            "label": FEATURE_LABELS[feat],
            "value": v,
            "display_value": display_value,
            "impact": impact,
            "importance": importance,
            "sensitivity": sens,
            "bar_pct": bar_pct,
        })

    factors.sort(key=lambda x: abs(x["sensitivity"]), reverse=True)
    return factors


def _compute_risk(input_values: dict, predicted_class: str, proba: np.ndarray, classes_list: list) -> str:
    low_class_idx = classes_list.index("LOW") if "LOW" in classes_list else -1
    low_class_proba = float(proba[low_class_idx]) if low_class_idx >= 0 else 0.0

    weak_count = sum(1 for feat, threshold in _HEALTHY_MIN.items() if input_values[feat] < threshold)

    if predicted_class == "LOW" or low_class_proba >= 0.45 or weak_count >= 4:
        return "HIGH"
    if predicted_class == "MEDIUM" or weak_count >= 2 or low_class_proba >= 0.20:
        return "MODERATE"
    return "LOW"
