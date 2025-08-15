Lab 5 – Model Implementation & Evaluation Pipeline
1) EDA (why: data quality, guide preprocessing)

Severe class imbalance (bankruptcy ≪ non‑bankruptcy) → use stratified split + class weighting.

Many correlated ratios → simple correlation filtering to reduce multicollinearity.

Few/zero missing values in Kaggle CSV; no heavy imputation needed.

Distribution spread varies → standardize for LR/XGB; trees are scale‑invariant.

Figures

Class distribution:

Histograms sample:

Correlation heatmap:

2) Preprocessing (why: consistent inputs across models)

Target = "Bankrupt?"; features are numeric ratios.

Split: train/test = 80/20, stratified.

Scaling: StandardScaler inside pipelines for LogReg and XGB; none for RF.

Imbalance: class_weight='balanced' (LR, RF) and scale_pos_weight (XGB).

Feature reduction: drop highly correlated features (see selected file below).

Artifacts

Selected features → output/selected_features.txt

3) Feature Selection (simple)

Correlation filter removed near‑duplicate ratios.

Kept 77 features (this run); improved LR stability/interpretability.

Trees remained robust after filtering.

4) Hyperparameter Tuning (simple & fast)

RandomizedSearchCV with StratifiedKFold=5 for LR / RF / XGB.

Narrow, sensible ranges to control runtime.

Best model selected by test ROC‑AUC.

5) Model Training

Benchmark: Logistic Regression

Tree Models: Random Forest, XGBoost

Saved with joblib:

output/model_logreg.joblib

output/model_rf.joblib

output/model_xgb.joblib

6) Evaluation & Comparison (generalization check)

Metrics table (train/test ROC‑AUC, F1, Brier, LogLoss): output/model_comparison.csv.

ROC & PR curves + Calibration for each model.

Figures

LogReg:

RF:

XGB:

Conclusion

XGB performed best (this run: test ROC‑AUC ≈ 0.958).

Train vs test curves align → minimal overfitting.

7) SHAP (interpretability)

Method: shap.TreeExplainer on XGB; summary plots below.

Top drivers align with finance intuition: leverage, liquidity, profitability ratios.

Figures

SHAP summary (bar):

SHAP summary (beeswarm):

8) PSI (stability / drift)

Train vs test PSI on features — all < 0.1 (stable).

Action rule: PSI ≥ 0.25 → investigate/retrain.

Artifacts

PSI top‑k:

Full table: output/psi_summary.csv

9) Challenges & Reflections

Class imbalance → weights & calibrated probabilities improved Brier.

Multicollinearity → correlation filter stabilized LR.

Runtime constraints → randomized search with tight spaces, fixed seeds.

Deliverable rigor → saved artifacts; reproducible pipeline.


Q1. Main challenges & how you overcame them

Severe class imbalance → used class weights + calibrated probabilities; improved Brier/PR‑AUC.

Multicollinearity among ratios → correlation filtering; stabilized LR and improved generalization.

Runtime limits → RandomizedSearchCV with tight ranges & StratifiedKFold, fixed seeds.

Deliverable rigor → pipeline saves all plots & CSVs to output/ for easy review.

Q2. How Lab 4 influenced Lab 5

Model choices (LR baseline, tree ensembles) and imbalance strategy came directly from Lab 4.

Preprocessing (scaling choices) and feature filtering mirrored Lab 4 guidance.

PSI & SHAP were planned in Lab 4 → implemented exactly the same way.

Evaluation focused on ROC‑AUC + Brier + calibration curves, as justified in Lab 4.

Q3. Recommended model for deployment & why

XGBoost: highest test ROC‑AUC (~0.958 on this run), well‑calibrated after calibration step.

Robust to mixed feature scales; handles nonlinearity; stable train/test gap (low overfitting).

SHAP provides clear, regulator‑friendly explanations.

Monitoring ready: PSI added to detect drift pre‑emptively.