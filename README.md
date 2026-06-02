# UFC Fight Outcome Prediction

This repository contains a machine learning project investigating whether 
UFC fight outcomes can be predicted using historical performance data. 
The project was submitted as part of the Machine Learning and Deep Learning 
course (CDSCO2041C) at Copenhagen Business School.

[Read the full report](Report.pdf)

---

## TL;DR
XGBoost outperforms all other models on structured UFC fight data, but 
no model can fully overcome the inherent unpredictability of MMA. 
The key challenge is not beating a naive baseline in accuracy, but 
learning to predict both wins and losses in an imbalanced dataset.

---

## Tech Stack
**Core:** Python · Scikit-learn · XGBoost · TensorFlow/Keras

**Data & Visualization:** Pandas · NumPy · Matplotlib · Seaborn · SHAP

**Topics:** Sports Outcome Prediction · Feature Engineering · 
Class Imbalance · Gradient Boosting · Deep Learning · SHAP Analysis

---

## Research Goal
We specifically examine which machine learning model best predicts UFC 
fight outcomes, whether any model can outperform a naive baseline that 
always predicts a win for the favored fighter, and which fighter 
characteristics most strongly drive predictions.

---

## Methodology
We use two datasets covering all recorded UFC fights since 1994 — 
fight-level statistics and fighter-specific physical attributes — 
resulting in 8,114 fights across 228 columns. To avoid data leakage, 
all post-fight statistics were converted into one-fight-lagged averages, 
providing a genuine pre-fight view. Fighter differentials were computed 
by subtracting fighter 2's stats from fighter 1's, and a flipping 
strategy was applied to augment training data and address class imbalance.

Four models of increasing complexity were trained and compared:
  - **Logistic Regression:** interpretable linear baseline
  - **Random Forest:** ensemble method capturing nonlinear interactions
  - **XGBoost:** gradient boosting with sequential tree construction
  - **Deep Neural Network:** shallow MLP with binary cross-entropy loss

Classical models used a fixed 70/15/15 train/validation/test split, 
while the DNN used 5-fold cross-validation for more robust estimates 
on the limited dataset.

---

## Key Findings

**XGBoost performed best overall**, achieving:
- Precision: **0.49 / 0.72** (loss / win) — of all predicted outcomes, 
  these shares were correct per class
- Recall: **0.52 / 0.69** — share of actual outcomes correctly identified 
  per class
- F1@class 0: **0.50** — balanced performance on the harder-to-predict 
  loss class
- F1@class 1: **0.71** — strong performance on the majority win class
- AUC-ROC: **0.63** — model genuinely separates wins from losses beyond 
  random chance

| Model | Accuracy | AUC-ROC | F1 (Loss) | F1 (Win) |
|---|---|---|---|---|
| Logistic Regression | 0.62 | 0.62 | 0.51 | 0.69 |
| Random Forest | 0.61 | 0.62 | 0.51 | 0.68 |
| **XGBoost** | **0.63** | **0.63** | **0.50** | **0.71** |
| Deep Neural Network | 0.61 | 0.60 | 0.38 | 0.72 |

A naive baseline that always predicts a win for fighter 1 achieves 64% 
accuracy but with an AUC-ROC of 0.5 and an F1 of 0 for losses. 
Our models go beyond that by recognizing both outcomes and demonstrating 
learned structure beyond the base rate.

**The most influential predictive features (SHAP analysis):**

<img width="613" height="264" alt="image" src="https://github.com/user-attachments/assets/c06876e0-35f6-476d-892e-0ab9311f73c0" />


Age difference is the strongest predictor, with younger fighters 
associated with higher win probability. Prior wins, knockdowns per round, 
significant strikes landed, and takedowns per round round out the top 5, 
highlighting that past striking and grappling performance matters more 
than physical attributes alone.

---

## Conclusions
Predicting UFC fight outcomes from historical data is feasible but 
fundamentally constrained by the unpredictability of MMA. XGBoost 
provided the most balanced and reliable performance, supported by 
interpretable SHAP analysis. Still, factors like injuries, mindset, 
and tactical surprises remain outside the reach of any data-driven model. 
These models are best viewed as decision-support tools rather than 
definitive predictors.
