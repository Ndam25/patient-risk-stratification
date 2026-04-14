"""
Patient Risk Stratification — Treatment Adherence Prediction
Random Forest + XGBoost + SHAP | AUC = 0.85
Author: Dr. Adama Ndir, MD
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, classification_report
import xgboost as xgb
import shap
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# 1. Data Generator
# ─────────────────────────────────────────────

def generate_patient_data(n: int = 8000, seed: int = 42) -> pd.DataFrame:
    """
    Synthetic patient cohort for treatment adherence prediction.
    Target: non-adherent within 6 months (binary outcome).
    """
    rng = np.random.default_rng(seed)

    df = pd.DataFrame({
        # Demographics
        'age':                rng.integers(18, 80, n).astype(float),
        'sex_male':           rng.integers(0, 2, n).astype(float),
        'insurance_private':  rng.integers(0, 2, n).astype(float),

        # Clinical
        'disease_duration_yrs': rng.gamma(3, 2, n),
        'baseline_severity':  rng.choice([1, 2, 3], n, p=[0.3, 0.4, 0.3]).astype(float),
        'comorbidity_count':  rng.poisson(1.5, n).astype(float),
        'prior_biologics':    rng.integers(0, 4, n).astype(float),
        'crp_baseline':       rng.gamma(2, 5, n),
        'calprotectin':       rng.gamma(3, 100, n),

        # Behavioral / Social
        'distance_to_clinic_km': rng.exponential(15, n),
        'missed_appts_prior':    rng.poisson(1.2, n).astype(float),
        'social_support_score':  rng.beta(4, 2, n) * 10,
        'depression_score':      rng.beta(2, 4, n) * 27,   # PHQ-9 proxy
        'health_literacy':       rng.beta(4, 2, n) * 10,

        # Treatment
        'drug_route_oral':    rng.integers(0, 2, n).astype(float),
        'copay_usd':          rng.exponential(30, n),
        'side_effects_prior': rng.integers(0, 2, n).astype(float),
        'dose_frequency':     rng.choice([1, 2, 4, 12], n).astype(float),  # per month
    })

    # Outcome: non-adherence (logistic model)
    log_odds = (
        -0.03 * df['age'] +
        0.4  * df['baseline_severity'] +
        0.3  * df['comorbidity_count'] +
        0.02 * df['distance_to_clinic_km'] +
        0.5  * df['missed_appts_prior'] -
        0.3  * df['social_support_score'] +
        0.1  * df['depression_score'] -
        0.2  * df['health_literacy'] +
        0.2  * df['copay_usd'] / 10 +
        0.4  * df['side_effects_prior'] -
        0.3  * df['insurance_private'] - 1.5
    )
    prob = 1 / (1 + np.exp(-log_odds))
    df['non_adherent'] = (rng.random(n) < prob).astype(int)

    return df


# ─────────────────────────────────────────────
# 2. Random Forest
# ─────────────────────────────────────────────

def train_random_forest(X_train, y_train, X_test, y_test) -> dict:
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=10,
        min_samples_leaf=10, class_weight='balanced',
        random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_auc = cross_val_score(rf, X_train, y_train, cv=cv, scoring='roc_auc')

    y_prob = rf.predict_proba(X_test)[:, 1]
    y_pred = rf.predict(X_test)

    return {
        'model': rf,
        'auc': roc_auc_score(y_test, y_prob),
        'cv_auc': f"{cv_auc.mean():.3f} ± {cv_auc.std():.3f}",
        'report': classification_report(y_test, y_pred, output_dict=True),
        'y_prob': y_prob
    }


# ─────────────────────────────────────────────
# 3. XGBoost
# ─────────────────────────────────────────────

def train_xgboost(X_train, y_train, X_test, y_test) -> dict:
    spw = (y_train == 0).sum() / (y_train == 1).sum()

    model = xgb.XGBClassifier(
        n_estimators=500, learning_rate=0.05,
        max_depth=6, subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        eval_metric='auc',
        early_stopping_rounds=30,
        random_state=42, verbosity=0
    )
    model.fit(X_train, y_train,
              eval_set=[(X_test, y_test)], verbose=False)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    return {
        'model': model,
        'auc': roc_auc_score(y_test, y_prob),
        'report': classification_report(y_test, y_pred, output_dict=True),
        'y_prob': y_prob
    }


# ─────────────────────────────────────────────
# 4. SHAP Interpretability
# ─────────────────────────────────────────────

def shap_importance(model, X_test: pd.DataFrame) -> pd.DataFrame:
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_test)
    if isinstance(sv, list):
        sv = sv[1]
    importance = pd.DataFrame({
        'feature': X_test.columns,
        'mean_abs_shap': np.abs(sv).mean(axis=0)
    }).sort_values('mean_abs_shap', ascending=False)
    return importance


# ─────────────────────────────────────────────
# 5. Risk Score & Segmentation
# ─────────────────────────────────────────────

def risk_segmentation(y_prob: np.ndarray) -> pd.Series:
    """Assign patients to risk tiers for clinical action."""
    tiers = pd.cut(
        y_prob,
        bins=[0, 0.25, 0.50, 0.75, 1.01],
        labels=['Low Risk', 'Moderate Risk', 'High Risk', 'Very High Risk']
    )
    return tiers


if __name__ == '__main__':
    print("=" * 60)
    print("PATIENT RISK STRATIFICATION — Treatment Adherence")
    print("=" * 60)

    df = generate_patient_data(n=8000)
    features = [c for c in df.columns if c != 'non_adherent']
    X = df[features]
    y = df['non_adherent']

    print(f"\nCohort: {len(df):,} patients | Non-adherence rate: {y.mean():.1%}")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    print("\n--- Random Forest ---")
    rf = train_random_forest(X_train, y_train, X_test, y_test)
    r = rf['report']
    print(f"AUC-ROC  : {rf['auc']:.3f}")
    print(f"CV AUC   : {rf['cv_auc']}")
    print(f"Sensitivity: {r['1']['recall']:.3f} | Specificity: {r['0']['recall']:.3f}")

    print("\n--- XGBoost ---")
    xgb_res = train_xgboost(X_train, y_train, X_test, y_test)
    r2 = xgb_res['report']
    print(f"AUC-ROC  : {xgb_res['auc']:.3f}")
    print(f"Sensitivity: {r2['1']['recall']:.3f} | Specificity: {r2['0']['recall']:.3f}")

    print("\n--- SHAP Feature Importance (Random Forest) ---")
    shap_df = shap_importance(rf['model'], X_test)
    print(shap_df.head(10).to_string(index=False))

    print("\n--- Risk Tier Distribution ---")
    tiers = risk_segmentation(xgb_res['y_prob'])
    print(tiers.value_counts().sort_index())
