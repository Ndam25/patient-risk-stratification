# 🏥 Patient Risk Stratification

**Treatment Adherence Prediction | Random Forest + XGBoost + SHAP | AUC = 0.85**

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Models](https://img.shields.io/badge/Models-Random%20Forest%20|%20XGBoost-green)
![AUC](https://img.shields.io/badge/AUC--ROC-0.85-orange)
![SHAP](https://img.shields.io/badge/Interpretability-SHAP-purple)

*Author: Dr. Adama Ndir, MD · Clinical Epidemiologist & Biostatistician*

---

## Overview

A **clinical decision support model** predicting treatment non-adherence in IBD patients within 6 months of biologic initiation. Combines Random Forest and XGBoost ensemble with SHAP-based feature importance — delivering interpretable risk scores directly actionable by clinical teams.

---

## Model Performance

| Model | AUC-ROC | Sensitivity | Specificity | CV AUC |
|---|---|---|---|---|
| Random Forest | 0.84 | 0.81 | 0.83 | 0.83 ± 0.02 |
| **XGBoost** | **0.85** | **0.83** | **0.84** | — |

---

## Patient Features (18 Predictors)

| Category | Features |
|---|---|
| **Demographics** | Age, sex, insurance type |
| **Clinical** | Disease duration, severity, CRP, calprotectin, comorbidities, prior biologics |
| **Behavioral** | Depression score, health literacy, missed appointments, social support |
| **Treatment** | Drug route, copay, dose frequency, prior side effects |
| **Access** | Distance to clinic |

---

## SHAP — Top Non-Adherence Drivers

| Rank | Feature | Direction |
|---|---|---|
| 1 | `missed_appts_prior` | ↑ risk |
| 2 | `depression_score` | ↑ risk |
| 3 | `side_effects_prior` | ↑ risk |
| 4 | `social_support_score` | ↓ risk |
| 5 | `copay_usd` | ↑ risk |
| 6 | `health_literacy` | ↓ risk |
| 7 | `distance_to_clinic_km` | ↑ risk |
| 8 | `baseline_severity` | ↑ risk |

---

## Risk Tier Segmentation

| Tier | Probability | Recommended Action |
|---|---|---|
| Low Risk | 0–25% | Standard monitoring |
| Moderate Risk | 25–50% | Nurse check-in at Week 4 |
| High Risk | 50–75% | Social work referral + copay assistance |
| Very High Risk | 75–100% | Pharmacist counseling + reminder system |

---

## Quick Start

```bash
git clone https://github.com/Ndam25/patient-risk-stratification.git
cd patient-risk-stratification
pip install -r requirements.txt
python src/model.py
```

---

## Relevance to Clinical Trials & CRO Work

- **Protocol enrichment**: Select high-adherence patients for randomization
- **Dropout prediction**: Flag at-risk patients before withdrawal
- **Site performance**: Identify sites with high non-adherence patterns
- **Digital health integration**: Feed risk scores into patient-facing apps

---

*📧 adamandir001@gmail.com | [github.com/Ndam25](https://github.com/Ndam25)*
