"""
Lab 5 - End-to-end training pipeline 
- EDA
- Preprocessing 
- Simple feature selection 
- Hyperparameter tuning  for 3 models
- Training + cross-validated evaluation
- Calibration/Brier/ROC plots 
- SHAP for best model
- PSI  with bar chart + table

"""

from __future__ import annotations

import argparse
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# Core
import numpy as np
import pandas as pd

# Plot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score, roc_curve,
    average_precision_score, precision_recall_curve,
    f1_score, brier_score_loss
)
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

# XGBoost (tree model)
from xgboost import XGBClassifier

# SHAP
import shap

# Save models
import joblib


# ----------------------------
# Utils
# ----------------------------
def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_fig(path: Path, tight: bool = True):
    if tight:
        plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


# ----------------------------
# Step 1 - EDA (minimal but useful)
# ----------------------------
def eda(df: pd.DataFrame, target: str, out: Path) -> None:
    out_eda = ensure_dir(out / "eda")

    # shape + dtypes
    (out_eda / "info.txt").write_text(
        f"Shape: {df.shape}\n\nDtypes:\n{df.dtypes.to_string()}\n",
        encoding="utf-8",
    )

    # missing summary
    miss = df.isna().sum().sort_values(ascending=False)
    miss = miss[miss > 0]
    if miss.empty:
        pd.DataFrame({"message": ["no missing values found"]}).to_csv(out_eda / "missing.csv", index=False)
    else:
        miss.to_frame("n_missing").assign(pct=lambda s: s["n_missing"] / len(df)).to_csv(out_eda / "missing.csv")

    # class distribution
    assert target in df.columns, f'Target "{target}" not found'
    counts = df[target].value_counts().sort_index()
    ax = counts.plot(kind="bar", rot=0, title="Class Distribution")
    ax.set_xlabel(target); ax.set_ylabel("Count")
    save_fig(out_eda / "class_distribution.png")
    counts.to_frame("count").assign(share=counts / counts.sum()).to_csv(out_eda / "class_distribution.csv")

    # correlation heatmap (numeric)
    num_df = df.select_dtypes(include=[np.number])
    if not num_df.empty:
        plt.figure(figsize=(12, 9))
        sns.heatmap(num_df.corr(numeric_only=True), cmap="coolwarm", center=0, cbar=True)
        plt.title("Correlation Heatmap")
        save_fig(out_eda / "corr_heatmap.png")

    # sample histograms
    cols = [c for c in num_df.columns if c != target][:12]
    if cols:
        n = len(cols)
        ncols = 3
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.5 * nrows))
        axes = axes.flatten()
        for i, col in enumerate(cols):
            sns.histplot(num_df[col], bins=30, ax=axes[i])
            axes[i].set_title(col)
        for j in range(len(cols), len(axes)):
            fig.delaxes(axes[j])
        fig.suptitle("Sample Feature Histograms", y=1.02)
        save_fig(out_eda / "histograms.png")


# ----------------------------
# Step 2 - Preprocess & split
# ----------------------------
def preprocess_and_split(
    df: pd.DataFrame,
    target: str,
    test_size: float,
    random_state: int
):
    # Drop rows with any missing (dataset usually clean)
    df = df.dropna().reset_index(drop=True)

    y = df[target].astype(int).values
    X = df.drop(columns=[target])

    # stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    return X_train, X_test, y_train, y_test


# ----------------------------
# Step 3 - Simple feature selection
#  Drop any numeric pair with |corr| > threshold (keep first)
# ----------------------------
def correlation_filter(X: pd.DataFrame, threshold: float = 0.95) -> list[str]:
    num = X.select_dtypes(include=[np.number])
    corr = num.corr(numeric_only=True).abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if any(upper[c] > threshold)]
    keep = [c for c in X.columns if c not in to_drop]
    return keep


# ----------------------------
# Step 4/5 - Models, tuning, training
# ----------------------------
def build_model_spaces(pos_weight: float, random_state: int):
    # Logistic Regression (benchmark)
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, solver="lbfgs", n_jobs=None)),
    ])
    lr_search = {
        "clf__C": np.logspace(-2, 2, 10)
    }

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    rf_search = {
        "n_estimators": [200, 300, 500],
        "max_depth": [None, 6, 10, 14],
        "min_samples_split": [2, 5, 10]
    }

    # XGBoost (weight rare class)
    xgb = XGBClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=pos_weight,
        random_state=random_state,
        tree_method="hist",
        n_jobs=-1,
    )
    xgb_search = {
        "n_estimators": [300, 400, 600],
        "max_depth": [3, 4, 6],
        "learning_rate": [0.03, 0.05, 0.1],
        "subsample": [0.8, 0.9, 1.0],
        "colsample_bytree": [0.8, 0.9, 1.0],
        "reg_lambda": [0.5, 1.0, 2.0],
    }

    return (
        ("logreg", lr_pipe, lr_search),
        ("rf", rf, rf_search),
        ("xgb", xgb, xgb_search),
    )


def randomized_search(
    name: str,
    model,
    param_space: dict,
    X: pd.DataFrame,
    y: np.ndarray,
    random_state: int,
    n_iter: int = 15,
    cv_splits: int = 5,
):
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    rs = RandomizedSearchCV(
        model,
        param_distributions=param_space,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        random_state=random_state,
        verbose=0,
        refit=True,
    )
    rs.fit(X, y)
    return rs.best_estimator_, rs.best_params_, rs.best_score_


# ----------------------------
# Step 6 - Evaluation & plots
# ----------------------------
def evaluate_and_plot(name: str, model, X_tr, y_tr, X_te, y_te, out: Path) -> dict:
    out_model = ensure_dir(out / f"eval_{name}")

    # probabilities
    p_tr = model.predict_proba(X_tr)[:, 1]
    p_te = model.predict_proba(X_te)[:, 1]

    # metrics
    roc_tr = roc_auc_score(y_tr, p_tr)
    roc_te = roc_auc_score(y_te, p_te)
    ap_tr = average_precision_score(y_tr, p_tr)
    ap_te = average_precision_score(y_te, p_te)
    f1_tr = f1_score(y_tr, (p_tr >= 0.5).astype(int))
    f1_te = f1_score(y_te, (p_te >= 0.5).astype(int))
    brier_tr = brier_score_loss(y_tr, p_tr)
    brier_te = brier_score_loss(y_te, p_te)

    # ROC curve (train vs test)
    fpr_tr, tpr_tr, _ = roc_curve(y_tr, p_tr)
    fpr_te, tpr_te, _ = roc_curve(y_te, p_te)
    plt.figure(figsize=(6, 4))
    plt.plot(fpr_tr, tpr_tr, label=f"Train ROC-AUC={roc_tr:.3f}")
    plt.plot(fpr_te, tpr_te, label=f"Test ROC-AUC={roc_te:.3f}")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"ROC — {name}")
    plt.legend()
    save_fig(out_model / "roc.png")

    # Calibration curves
    for split, y_true, p in [("train", y_tr, p_tr), ("test", y_te, p_te)]:
        prob_true, prob_pred = calibration_curve(y_true, p, n_bins=10, strategy="quantile")
        plt.plot(prob_pred, prob_true, marker="o", label=split)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("Predicted probability"); plt.ylabel("Observed frequency")
    plt.title(f"Calibration — {name}")
    plt.legend()
    save_fig(out_model / "calibration.png")

    # Precision-Recall curve (optional but nice)
    pr_tr, rc_tr, _ = precision_recall_curve(y_tr, p_tr)
    pr_te, rc_te, _ = precision_recall_curve(y_te, p_te)
    plt.figure(figsize=(6, 4))
    plt.plot(rc_tr, pr_tr, label=f"Train AP={ap_tr:.3f}")
    plt.plot(rc_te, pr_te, label=f"Test AP={ap_te:.3f}")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"PR — {name}")
    plt.legend()
    save_fig(out_model / "pr.png")

    # return metric dict
    return {
        "model": name,
        "roc_auc_train": roc_tr,
        "roc_auc_test": roc_te,
        "ap_train": ap_tr,
        "ap_test": ap_te,
        "f1_train": f1_tr,
        "f1_test": f1_te,
        "brier_train": brier_tr,
        "brier_test": brier_te,
    }


# ----------------------------
# Step 7 - SHAP for best model
# ----------------------------
def run_shap(name: str, model, X_train: pd.DataFrame, out: Path) -> None:
    out_shap = ensure_dir(out / f"shap_{name}")

    # use a small sample for speed
    sample = min(500, len(X_train))
    Xs = X_train.sample(sample, random_state=42)

    try:
        if hasattr(model, "get_booster") or isinstance(model, XGBClassifier):
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(Xs)
        else:
            # generic
            explainer = shap.Explainer(model.predict_proba, Xs, seed=42)
            sv = explainer(Xs)
    except Exception as e:
        (out_shap / "error.txt").write_text(str(e))
        return

    # bar summary
    plt.figure(figsize=(8, 5))
    shap.summary_plot(sv, Xs, plot_type="bar", show=False)
    save_fig(out_shap / "summary_bar.png")

    # beeswarm
    plt.figure(figsize=(8, 5))
    shap.summary_plot(sv, Xs, show=False)
    save_fig(out_shap / "summary_beeswarm.png")


# ----------------------------
# Step 8 - PSI (train vs test)
# ----------------------------
def psi_for_feature(a: np.ndarray, b: np.ndarray, bins: int = 10) -> float:
    a = pd.Series(a).astype(float)
    b = pd.Series(b).astype(float)

    all_vals = pd.concat([a, b], ignore_index=True)
    if all_vals.min() == all_vals.max():
        return 0.0

    edges = np.linspace(all_vals.min(), all_vals.max(), bins + 1)

    a_b = pd.cut(a, bins=edges, include_lowest=True)
    b_b = pd.cut(b, bins=edges, include_lowest=True)

    # convert to Series before value_counts to use normalize=...
    a_pct = pd.Series(a_b).value_counts(normalize=True, dropna=False).sort_index()
    b_pct = pd.Series(b_b).value_counts(normalize=True, dropna=False).sort_index()

    a_pct, b_pct = a_pct.align(b_pct, fill_value=0.0)
    a_pct = a_pct.replace(0, 1e-6)
    b_pct = b_pct.replace(0, 1e-6)

    return float(np.sum((a_pct - b_pct) * np.log(a_pct / b_pct)))



# --- PSI utilities ---
from pathlib import Path
import matplotlib.pyplot as plt

def compute_and_plot_psi(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    out_dir: str | Path,
    bins: int = 10,
    top_k: int = 20,
) -> pd.DataFrame:
    """
    Compute PSI for numeric features between train and test, save CSV + bar plot,
    and return a DataFrame with columns: ['feature', 'psi'] sorted desc.

    Files written:
      - <out_dir>/psi_summary.csv
      - <out_dir>/psi_topk.png
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # numeric columns only (PSI with categorical encoding is different)
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()

    rows: list[dict] = []
    for col in num_cols:
        try:
            psi_val = psi_for_feature(
                X_train[col].to_numpy(), X_test[col].to_numpy(), bins=bins
            )
            rows.append({"feature": col, "psi": float(psi_val)})
        except Exception as e:
            # don't crash the pipeline for one bad column
            rows.append({"feature": col, "psi": np.nan})

    psi_df = pd.DataFrame(rows).dropna(subset=["psi"]).sort_values("psi", ascending=False)

    # Save summary
    psi_df.to_csv(out_dir / "psi_summary.csv", index=False)

    # Plot top-k PSI bars
    top = psi_df.head(top_k)
    plt.figure(figsize=(8, max(4, 0.35 * len(top))))
    plt.barh(top["feature"][::-1], top["psi"][::-1])
    plt.xlabel("PSI")
    plt.title(f"Top {min(top_k, len(psi_df))} PSI Features (Train vs Test)")
    plt.tight_layout()
    plt.savefig(out_dir / "psi_topk.png", dpi=200)
    plt.close()

    return psi_df



# ----------------------------
# Orchestration
# ----------------------------
def main(
    data_path: str,
    target: str,
    out_dir: str,
    test_size: float,
    random_state: int,
):
    out = ensure_dir(out_dir)
    df = pd.read_csv(data_path)

    # 1) EDA
    eda(df, target, out)

    # 2) Preprocess + split
    X_train, X_test, y_train, y_test = preprocess_and_split(df, target, test_size, random_state)

    # 3) Feature selection (simple correlation filter)
    keep_cols = correlation_filter(X_train, threshold=0.95)
    X_train = X_train[keep_cols].copy()
    X_test = X_test[keep_cols].copy()
    Path(out / "selected_features.txt").write_text("\n".join(keep_cols), encoding="utf-8")

    # Class imbalance weights
    pos = (y_train == 1).sum()
    neg = (y_train == 0).sum()
    scale_pos_weight = max(1.0, neg / max(1, pos))

    # 4/5) Tuning & training
    models = build_model_spaces(scale_pos_weight, random_state)
    all_metrics = []
    best_name, best_roc = None, -1
    best_model = None

    for name, model, space in models:
        print(f" Tuning {name} ...")
        best_est, best_params, best_cv = randomized_search(
            name=name,
            model=model,
            param_space=space,
            X=X_train,
            y=y_train,
            random_state=random_state,
            n_iter=12,           # small for speed
            cv_splits=5,
        )
        # save tuned estimator
        joblib.dump(best_est, out / f"model_{name}.joblib")

        # 6) Evaluate, plot
        metrics = evaluate_and_plot(name, best_est, X_train, y_train, X_test, y_test, out)
        metrics.update({"best_cv_auc": best_cv, "best_params": str(best_params)})
        all_metrics.append(metrics)

        # track best by test ROC-AUC
        if metrics["roc_auc_test"] > best_roc:
            best_roc = metrics["roc_auc_test"]
            best_name = name
            best_model = best_est

    # save comparison table
    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.sort_values("roc_auc_test", ascending=False).to_csv(out / "model_comparison.csv", index=False)

    # 7) SHAP for best model
    if best_model is not None:
        run_shap(best_name, best_model, X_train, out)

    # 8) PSI train vs test
    psi_df = compute_and_plot_psi(X_train, X_test, out)

    print("\n DONE")
    print(f"Best model: {best_name} (test ROC-AUC={best_roc:.3f})")
    print(f"Artifacts in: {Path(out).resolve()}")
    print(f"Selected features: {len(keep_cols)}")
    print(f"PSI top rows:\n{psi_df.head()}")


# ----------------------------
# CLI
# ----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lab 5 end-to-end pipeline")
    parser.add_argument("--data", type=str, default="data/data.csv")
    parser.add_argument("--target", type=str, default="Bankrupt?")
    parser.add_argument("--out", type=str, default="outputs")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    main(args.data, args.target, args.out, args.test_size, args.random_state)
