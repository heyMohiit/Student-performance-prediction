import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st

from data_loader import load_dataset
from model import load_model, train_and_save
from prediction import predict
from recommendations import generate_recommendations
from visualization import (
    plot_feature_importance,
    plot_factor_bars,
    plot_confusion_matrix,
)

_CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "student_performance.csv")
_PKL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "student_performance_model.pkl")

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}
.stApp { background-color: #0f172a; color: #e2e8f0; }
section[data-testid="stSidebar"] { display: none !important; }
.block-container { padding: 1.75rem 2.25rem 2.5rem; max-width: 1380px; }
h1, h2, h3, h4 {
    font-family: 'Space Grotesk', sans-serif;
    color: #f1f5f9;
    font-weight: 700;
    letter-spacing: -0.025em;
}
label[data-testid="stWidgetLabel"] p {
    color: #94a3b8 !important;
    font-size: 0.84rem;
    font-weight: 500;
    letter-spacing: 0.03em;
    font-family: 'IBM Plex Sans', sans-serif;
}
.stSlider [data-testid="stTickBarMin"],
.stSlider [data-testid="stTickBarMax"] { color: #475569; font-size: 0.72rem; }
.stSlider > div > div > div { background: #14b8a6 !important; }
.stButton > button {
    background-color: #14b8a6;
    color: #0f172a;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 0.95rem;
    letter-spacing: 0.02em;
    border: none;
    border-radius: 6px;
    padding: 0.65rem 2rem;
    width: 100%;
    transition: background-color 0.15s ease, transform 0.1s ease;
}
.stButton > button:hover { background-color: #0d9488; }
.stButton > button:active { transform: scale(0.988); }
div[data-testid="stExpander"] {
    background: #1e293b;
    border: 1px solid #334155 !important;
    border-radius: 8px;
}
div[data-testid="stExpander"] summary { color: #94a3b8; font-size: 0.85rem; font-weight: 500; }

.eyebrow {
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #14b8a6;
    margin-bottom: 0.35rem;
}
.page-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.95rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: #f1f5f9;
    line-height: 1.15;
    margin: 0 0 0.4rem 0;
}
.page-subtitle {
    font-size: 0.875rem;
    color: #64748b;
    max-width: 520px;
    line-height: 1.55;
    margin: 0;
}
.section-label {
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #94a3b8;
    margin-bottom: 0.85rem;
}
.divider { border: none; border-top: 1px solid #1e293b; margin: 1.5rem 0; }
.metric-card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 0.95rem 1.15rem;
}
.metric-card-label {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 0.25rem;
}
.metric-card-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.65rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1;
}
.result-banner {
    border-radius: 8px;
    padding: 1.35rem 1.65rem;
    margin-bottom: 1.15rem;
    border: 1px solid;
}
.banner-high { background: #022c22; border-color: #14b8a6; }
.banner-medium { background: #1c1107; border-color: #f59e0b; }
.banner-low { background: #1c0a10; border-color: #f43f5e; }
.perf-label {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.85rem;
    font-weight: 700;
    letter-spacing: -0.04em;
    line-height: 1;
}
.c-high { color: #14b8a6; }
.c-medium { color: #f59e0b; }
.c-low { color: #f43f5e; }
.prob-card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 0.85rem 0.95rem;
    text-align: center;
}
.prob-card-label {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 0.25rem;
}
.prob-card-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.45rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1;
}
.factor-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.55rem 0;
    border-bottom: 1px solid #1e293b;
    gap: 0.75rem;
}
.factor-name { color: #e2e8f0; font-size: 0.875rem; font-weight: 500; flex: 1.5; min-width: 120px; }
.factor-val { color: #94a3b8; font-size: 0.85rem; font-variant-numeric: tabular-nums; flex: 0.8; }
.factor-bar-wrap { flex: 1.5; height: 6px; background: #0f172a; border-radius: 3px; overflow: hidden; margin: 0 0.5rem; }
.factor-bar-fill { height: 100%; border-radius: 3px; }
.badge {
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    padding: 0.2rem 0.55rem;
    border-radius: 4px;
    white-space: nowrap;
    text-align: center;
}
.b-strong { background: #022c22; color: #14b8a6; border: 1px solid #14b8a6; }
.b-positive { background: #052e16; color: #34d399; border: 1px solid #34d399; }
.b-moderate { background: #1e293b; color: #94a3b8; border: 1px solid #475569; }
.b-neutral { background: #1e293b; color: #64748b; border: 1px solid #334155; }
.b-negative { background: #1c0a10; color: #f43f5e; border: 1px solid #f43f5e; }
.b-strong-neg { background: #2a0812; color: #fb7185; border: 1px solid #e11d48; }

.rec-card {
    background: #1e293b;
    border: 1px solid #334155;
    border-left: 3px solid #14b8a6;
    border-radius: 0 8px 8px 0;
    padding: 0.85rem 1.1rem;
    margin-bottom: 0.65rem;
}
.rec-cat {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #14b8a6;
    margin-bottom: 0.2rem;
}
.rec-body {
    font-size: 0.85rem;
    color: #cbd5e1;
    line-height: 1.5;
}
.empty-state {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    min-height: 380px;
    border: 1px dashed #334155;
    border-radius: 10px;
    text-align: center;
    padding: 2.5rem 1.5rem;
}
.empty-icon { font-size: 2.2rem; color: #1e293b; margin-bottom: 1rem; }
.empty-step {
    display: flex;
    align-items: flex-start;
    gap: 0.75rem;
    text-align: left;
    margin-bottom: 0.65rem;
    max-width: 380px;
}
.step-num {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.72rem;
    font-weight: 700;
    color: #14b8a6;
    background: #022c22;
    border: 1px solid #14b8a6;
    border-radius: 4px;
    padding: 0.15rem 0.45rem;
    flex-shrink: 0;
    margin-top: 0.1rem;
}
.step-text { color: #94a3b8; font-size: 0.82rem; line-height: 1.45; }
.eval-badge {
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #94a3b8;
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 0.25rem 0.55rem;
    display: inline-block;
    margin-bottom: 0.75rem;
}
.risk-high { color: #f43f5e; font-family: 'Space Grotesk', sans-serif; font-weight: 700; }
.risk-moderate { color: #f59e0b; font-family: 'Space Grotesk', sans-serif; font-weight: 700; }
.risk-low { color: #14b8a6; font-family: 'Space Grotesk', sans-serif; font-weight: 700; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def _load_bundle():
    df = load_dataset(_CSV_PATH)
    if not os.path.exists(_PKL_PATH):
        bundle = train_and_save(df, _PKL_PATH)
    else:
        try:
            bundle = load_model(_PKL_PATH)
            if "metrics" not in bundle:
                bundle = train_and_save(df, _PKL_PATH)
        except Exception:
            bundle = train_and_save(df, _PKL_PATH)
    return bundle


def _badge_cls(impact: str) -> str:
    return {
        "Strong positive": "b-strong",
        "Positive": "b-positive",
        "Moderate positive": "b-moderate",
        "Neutral": "b-neutral",
        "Negative": "b-negative",
        "Strong negative": "b-strong-neg",
    }.get(impact, "b-neutral")


def _bar_color(impact: str) -> str:
    return {
        "Strong positive": "#14b8a6",
        "Positive": "#34d399",
        "Moderate positive": "#64748b",
        "Neutral": "#475569",
        "Negative": "#f43f5e",
        "Strong negative": "#be123c",
    }.get(impact, "#475569")


def _banner_cls(perf: str) -> str:
    return {"HIGH": "banner-high", "MEDIUM": "banner-medium", "LOW": "banner-low"}.get(perf, "banner-low")


def _color_cls(perf: str) -> str:
    return {"HIGH": "c-high", "MEDIUM": "c-medium", "LOW": "c-low"}.get(perf, "")


def _risk_cls(risk: str) -> str:
    return {"HIGH": "risk-high", "MODERATE": "risk-moderate", "LOW": "risk-low"}.get(risk, "")


def _render_left(bundle: dict):
    metrics = bundle["metrics"]
    feature_importance = bundle["feature_importance"]

    st.markdown('<div class="eyebrow">AI Academic Intelligence</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="page-title">Student Performance Predictor</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">Estimates academic performance tier from historical behavioral '
        'and academic metrics using a supervised machine learning classifier.</p>',
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:1.25rem'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">Academic Inputs</div>', unsafe_allow_html=True)

    attendance = st.slider("Attendance Rate", 0.0, 100.0, 75.0, 0.5, format="%.1f%%")
    previous_marks = st.slider("Previous Semester Marks", 0.0, 100.0, 68.0, 0.5, format="%.1f%%")
    assignment_score = st.slider("Assignment Score (Avg)", 0.0, 100.0, 72.0, 0.5, format="%.1f%%")
    study_hours = st.slider("Study Hours / Day", 0.0, 24.0, 3.5, 0.5, format="%.1f h")
    internal_marks = st.slider("Internal Assessment", 0.0, 100.0, 70.0, 0.5, format="%.1f%%")

    st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)
    predict_clicked = st.button("Predict Performance")

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    st.markdown(
        '<div class="eval-badge">Model Evaluation — Not Student Prediction</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-label" style="margin-top:0.4rem">Model Diagnostics</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""
            <div class="metric-card" style="margin-bottom:0.55rem">
                <div class="metric-card-label">Global Accuracy</div>
                <div class="metric-card-value" style="color:#14b8a6">{metrics['accuracy']:.1%}</div>
            </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
            <div class="metric-card" style="margin-bottom:0.55rem">
                <div class="metric-card-label">Macro F1 Score</div>
                <div class="metric-card-value" style="color:#14b8a6">{metrics['f1_score']:.1%}</div>
            </div>""", unsafe_allow_html=True)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-label">Weighted Precision</div>
                <div class="metric-card-value" style="color:#94a3b8">{metrics['precision']:.1%}</div>
            </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-label">Weighted Recall</div>
                <div class="metric-card-value" style="color:#94a3b8">{metrics['recall']:.1%}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)
    with st.expander("Confusion Matrix"):
        fig_cm = plot_confusion_matrix(metrics["confusion_matrix"], metrics["classes"])
        st.pyplot(fig_cm, use_container_width=True)

    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">Global Feature Importance</div>', unsafe_allow_html=True)
    fig_fi = plot_feature_importance(feature_importance)
    st.pyplot(fig_fi, use_container_width=True)

    return {
        "attendance_percentage": attendance,
        "previous_marks_percentage": previous_marks,
        "assignment_score_percentage": assignment_score,
        "study_hours_per_day": study_hours,
        "internal_marks_percentage": internal_marks,
    }, predict_clicked


def _render_right_empty():
    st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">◈</div>
            <div style="margin-bottom:1.15rem; color:#94a3b8; font-size:0.85rem;
                        font-weight:600; letter-spacing:0.08em; text-transform:uppercase;">
                Awaiting Input
            </div>
            <div class="empty-step">
                <span class="step-num">1</span>
                <span class="step-text">Configure student attendance, marks, assignment score, study hours, and internal marks on the left.</span>
            </div>
            <div class="empty-step">
                <span class="step-num">2</span>
                <span class="step-text">Click <strong style="color:#14b8a6">Predict Performance</strong> to execute the machine learning inference pipeline.</span>
            </div>
            <div class="empty-step">
                <span class="step-num">3</span>
                <span class="step-text">Inspect predicted tier, model confidence, multi-class distribution, local factor sensitivity, and targeted recommendations.</span>
            </div>
        </div>
    """, unsafe_allow_html=True)


def _render_right_result(result: dict, recs: list):
    perf = result["performance"]
    conf = result["confidence"]
    risk = result["risk_level"]
    factors = result["factors"]
    probs = result["probabilities"]

    st.markdown(f"""
        <div class="result-banner {_banner_cls(perf)}">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.4rem;">
                <span style="font-size:0.68rem; font-weight:600; letter-spacing:0.1em;
                            text-transform:uppercase; color:#94a3b8;">
                    Predicted Performance Tier
                </span>
                <span class="{_risk_cls(risk)}" style="font-size:0.75rem; letter-spacing:0.06em;
                             background:#0f172a; padding:0.15rem 0.5rem; border-radius:4px; border:1px solid #334155;">
                    RISK: {risk}
                </span>
            </div>
            <div class="perf-label {_color_cls(perf)}">{perf}</div>
            <div style="display:flex; gap:2.5rem; margin-top:0.95rem; flex-wrap:wrap;">
                <div>
                    <div style="font-size:0.65rem; font-weight:600; letter-spacing:0.08em;
                                text-transform:uppercase; color:#64748b; margin-bottom:0.15rem;">
                        Model Confidence
                    </div>
                    <div style="font-family:'Space Grotesk',sans-serif; font-size:1.4rem;
                                font-weight:700; color:#f1f5f9; letter-spacing:-0.02em;">
                        {conf:.0%}
                    </div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    col_lo, col_me, col_hi = st.columns(3)
    for col, cls in zip([col_lo, col_me, col_hi], ["LOW", "MEDIUM", "HIGH"]):
        p = probs.get(cls, 0.0)
        clr = {"HIGH": "#14b8a6", "MEDIUM": "#f59e0b", "LOW": "#f43f5e"}[cls]
        is_selected = cls == perf
        border = f"border: 2px solid {clr}" if is_selected else "border: 1px solid #334155"
        with col:
            st.markdown(f"""
                <div class="prob-card" style="{border};">
                    <div class="prob-card-label">{cls} Tier</div>
                    <div class="prob-card-value" style="color:{clr if is_selected else '#64748b'}">
                        {p:.0%}
                    </div>
                </div>
            """, unsafe_allow_html=True)

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">Key Driving Factors</div>', unsafe_allow_html=True)

    factor_html = ""
    for f in factors:
        b_cls = _badge_cls(f["impact"])
        bar_col = _bar_color(f["impact"])
        factor_html += f"""
            <div class="factor-row">
                <span class="factor-name">{f['label']}</span>
                <span class="factor-val">{f['display_value']}</span>
                <div class="factor-bar-wrap">
                    <div class="factor-bar-fill" style="width:{f['bar_pct']}%; background:{bar_col};"></div>
                </div>
                <span class="badge {b_cls}">{f['impact']}</span>
            </div>"""
    st.markdown(f"<div style='margin-bottom:1rem'>{factor_html}</div>", unsafe_allow_html=True)

    fig_fac = plot_factor_bars(factors)
    st.pyplot(fig_fac, use_container_width=True)

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">Intervention Recommendations</div>', unsafe_allow_html=True)
    for rec in recs:
        cat = rec.get("category", "Recommendation")
        text = rec.get("text", str(rec))
        st.markdown(f"""
            <div class="rec-card">
                <div class="rec-cat">{cat}</div>
                <div class="rec-body">{text}</div>
            </div>
        """, unsafe_allow_html=True)


def main():
    with st.spinner("Loading model bundle…"):
        try:
            bundle = _load_bundle()
        except FileNotFoundError as exc:
            st.error(str(exc))
            st.stop()
        except Exception as exc:
            st.error(f"Initialisation error: {exc}")
            st.stop()

    left, right = st.columns([1, 1.65], gap="large")

    with left:
        try:
            input_values, predict_clicked = _render_left(bundle)
        except Exception as exc:
            st.error(f"UI error: {exc}")
            st.stop()

    with right:
        if not predict_clicked:
            _render_right_empty()
        else:
            try:
                result = predict(bundle, input_values)
                recs = generate_recommendations(input_values, result["factors"], result["performance"])
                _render_right_result(result, recs)
            except Exception as exc:
                st.error(f"Prediction error: {exc}")


if __name__ == "__main__":
    main()
