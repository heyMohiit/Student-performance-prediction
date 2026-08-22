from prediction import _HEALTHY_MIN, FEATURE_LABELS


def generate_recommendations(input_values: dict, factors: list, performance: str) -> list:
    weak_factors = [f for f in factors if f["impact"] in ("Negative", "Strong negative", "Neutral") or input_values[f["feature"]] < _HEALTHY_MIN[f["feature"]]]
    recs = []

    priority_order = [f["feature"] for f in factors]

    for feat in priority_order:
        v = float(input_values[feat])
        healthy_min = _HEALTHY_MIN[feat]
        is_weak = any(f["feature"] == feat for f in weak_factors)

        if not is_weak and v >= healthy_min:
            continue

        if feat == "attendance_percentage" and v < healthy_min:
            shortfall = healthy_min - v
            recs.append({
                "category": "Attendance",
                "text": f"Attendance is currently at {v:.1f}%, which is {shortfall:.1f}% below the {healthy_min:.0f}% benchmark. Target consistent lecture attendance to directly elevate foundation comprehension.",
                "priority": "High" if shortfall > 15 else "Medium"
            })

        elif feat == "previous_marks_percentage" and v < healthy_min:
            shortfall = healthy_min - v
            recs.append({
                "category": "Academic Foundation",
                "text": f"Prior semester score of {v:.1f}% indicates knowledge gaps in prerequisites. Schedule focused weekly review sessions on core concepts to build exam readiness.",
                "priority": "High" if shortfall > 15 else "Medium"
            })

        elif feat == "study_hours_per_day" and v < healthy_min:
            shortfall = healthy_min - v
            recs.append({
                "category": "Study Routine",
                "text": f"Daily study time of {v:.1f} hours is below the recommended {healthy_min:.1f} hours. Increasing structured self-study by {shortfall:.1f} hours daily will significantly boost retention.",
                "priority": "High" if shortfall > 1.5 else "Medium"
            })

        elif feat == "assignment_score_percentage" and v < healthy_min:
            shortfall = healthy_min - v
            recs.append({
                "category": "Assignments",
                "text": f"Assignment performance is {v:.1f}%. Completing practice problem sets and reviewing feedback on graded tasks will stabilize continuous assessment marks.",
                "priority": "Medium"
            })

        elif feat == "internal_marks_percentage" and v < healthy_min:
            shortfall = healthy_min - v
            recs.append({
                "category": "Internal Assessments",
                "text": f"Internal assessment score is {v:.1f}%. Active participation in practical labs and midterm reviews provides the highest leverage for internal score gains.",
                "priority": "Medium"
            })

        if len(recs) >= 3:
            break

    if not recs:
        if performance == "HIGH":
            recs.append({
                "category": "Optimization",
                "text": "All academic metrics are currently in optimal ranges. Maintain this study rhythm and consider exploring advanced coursework or peer tutoring.",
                "priority": "Low"
            })
        elif performance == "MEDIUM":
            lowest_factor = min(factors, key=lambda x: input_values[x["feature"]])
            recs.append({
                "category": "Targeted Uplift",
                "text": f"Performance is stable in the medium band. Prioritizing improvements in {lowest_factor['label']} will provide the strongest path toward the high-performance tier.",
                "priority": "Medium"
            })
        else:
            recs.append({
                "category": "Core Intervention",
                "text": "Prioritize raising attendance above 75% and establishing a minimum 3-hour daily study routine as the foundational intervention steps.",
                "priority": "High"
            })

    return recs[:3]
