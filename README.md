# Student Performance Predictor

A supervised machine-learning application that predicts student academic performance (LOW / MEDIUM / HIGH) from five input features. Provides model-derived confidence, academic risk level, local sensitivity-based factor analysis, and personalised recommendations.

## Features

- RandomForest classification (75% accuracy on held-out test set)
- Local perturbation-based explainability — factor labels derived from actual model sensitivity
- Risk level derived from predicted class, LOW-class probability, and healthy-threshold analysis
- Probability display for all three classes
- Actionable recommendations prioritised by model-detected weak areas
- Model evaluation clearly separated from student prediction
- Stitch-designed dark professional UI (Space Grotesk + IBM Plex Sans)

## Stack

Python · Pandas · Scikit-learn · Matplotlib · Streamlit · Joblib

## Setup and Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app loads `student_performance_model.pkl` on startup. If the file is missing, it retrains automatically from `student_performance.csv`.

## Structure

```
app.py                           Streamlit application
data_loader.py                   CSV loading and schema validation
model.py                         Training and model persistence
prediction.py                    Inference, sensitivity-based explainability, risk
recommendations.py               Recommendation engine
visualization.py                 Matplotlib chart functions
student_performance.csv          Training dataset (1,200 records)
student_performance_model.pkl    Trained RandomForest bundle
requirements.txt                 Pinned dependencies
```

## ML Workflow

```
student_performance.csv
        ↓
RandomForestClassifier (n=300, balanced, seed=42)
        ↓
student_performance_model.pkl  (clf + LabelEncoder + feature_importance + metrics)
        ↓
Streamlit app → predict() → local sensitivity → factors + risk + recommendations
```

## Limitations

- Model accuracy is ~75% on this synthetic dataset; confidence values reflect genuine model uncertainty.
- Factor labels are based on local perturbation sensitivity, not SHAP or causal analysis.
- Risk level is an academic signal, not a validated clinical or institutional metric.
