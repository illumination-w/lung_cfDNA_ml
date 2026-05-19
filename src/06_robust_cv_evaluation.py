"""
Robust 交叉验证评估
用 Repeated Stratified K-Fold 计算 AUC 的 95% 置信区间
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from xgboost import XGBClassifier

X_FILE = Path("outputs/X_matrix.parquet")
Y_FILE = Path("outputs/labels.csv")
METRICS_FILE = Path("outputs/robust_cv_metrics.json")
ROC_PNG = Path("outputs/robust_roc_with_ci.png")
DIST_PNG = Path("outputs/auc_distribution.png")
AUCS_FILE = Path("outputs/cv_fold_aucs.csv")

N_SPLITS = 5
N_REPEATS = 20
RANDOM_STATE = 42


def build_pipeline(scale_pos_weight):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold()),
        ("select", SelectKBest(score_func=f_classif, k=100)),
        ("clf", XGBClassifier(
            objective="binary:logistic", eval_metric="auc",
            tree_method="hist", n_estimators=150, max_depth=3,
            learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=1.0, random_state=RANDOM_STATE, n_jobs=4,
            scale_pos_weight=scale_pos_weight
        ))
    ])


def main():
    print("=" * 70)
    print(f"Robust CV: {N_REPEATS} repeats × {N_SPLITS} folds = {N_REPEATS*N_SPLITS} 次")
    print("=" * 70)
    
    X = pd.read_parquet(X_FILE)
    y = pd.read_csv(Y_FILE, index_col=0).iloc[:, 0].astype(int)
    y = y.loc[X.index]
    
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    scale_pos_weight = neg / max(pos, 1)
    
    pipe = build_pipeline(scale_pos_weight)
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    
    fold_aucs = []
    all_fprs, all_tprs = [], []
    
    for i, (tr, te) in enumerate(rskf.split(X, y)):
        Xt, Xv = X.iloc[tr], X.iloc[te]
        yt, yv = y.iloc[tr], y.iloc[te]
        
        pipe.fit(Xt, yt)
        proba = pipe.predict_proba(Xv)[:, 1]
        
        fold_aucs.append(roc_auc_score(yv, proba))
        fpr, tpr, _ = roc_curve(yv, proba)
        all_fprs.append(fpr)
        all_tprs.append(tpr)
        
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{N_REPEATS*N_SPLITS} 折, mean AUC = {np.mean(fold_aucs):.4f}")
    
    fold_aucs = np.array(fold_aucs)
    mean_auc = np.mean(fold_aucs)
    std_auc = np.std(fold_aucs)
    ci_low = np.percentile(fold_aucs, 2.5)
    ci_up = np.percentile(fold_aucs, 97.5)
    
    print(f"\nMean AUC: {mean_auc:.4f} ± {std_auc:.4f}")
    print(f"95% CI: [{ci_low:.4f}, {ci_up:.4f}]")
    
    # ROC with CI band
    mean_fpr = np.linspace(0, 1, 100)
    interp_tprs = []
    for f, t in zip(all_fprs, all_tprs):
        it = np.interp(mean_fpr, f, t)
        it[0] = 0.0
        interp_tprs.append(it)
    
    mean_tpr = np.mean(interp_tprs, axis=0)
    mean_tpr[-1] = 1.0
    std_tpr = np.std(interp_tprs, axis=0)
    tpr_up = np.minimum(mean_tpr + 1.96 * std_tpr, 1)
    tpr_lo = np.maximum(mean_tpr - 1.96 * std_tpr, 0)
    
    plt.figure(figsize=(8, 7))
    plt.fill_between(mean_fpr, tpr_lo, tpr_up, alpha=0.2, label="95% CI")
    plt.plot(mean_fpr, mean_tpr, lw=2, label=f"Mean ROC (AUC={mean_auc:.3f}±{std_auc:.3f})")
    plt.plot([0, 1], [0, 1], 'k--', lw=1)
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title(f"ROC with 95% CI (CI: {ci_low:.3f} - {ci_up:.3f})")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(ROC_PNG, dpi=150)
    plt.close()
    
    # AUC distribution
    plt.figure(figsize=(8, 5))
    plt.hist(fold_aucs, bins=20, edgecolor='black', alpha=0.7)
    plt.axvline(mean_auc, color='red', linestyle='--', label=f"Mean={mean_auc:.3f}")
    plt.axvline(ci_low, color='orange', linestyle=':', label=f"95% CI")
    plt.axvline(ci_up, color='orange', linestyle=':')
    plt.xlabel("AUC")
    plt.ylabel("Frequency")
    plt.title("AUC Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(DIST_PNG, dpi=150)
    plt.close()
    
    metrics = {
        "n_splits": N_SPLITS, "n_repeats": N_REPEATS,
        "mean_auc": float(mean_auc), "std_auc": float(std_auc),
        "ci_95_lower": float(ci_low), "ci_95_upper": float(ci_up),
        "min_auc": float(fold_aucs.min()), "max_auc": float(fold_aucs.max())
    }
    with open(METRICS_FILE, "w") as f:
        json.dump(metrics, f, indent=2)
    
    pd.DataFrame({"fold": range(1, len(fold_aucs)+1), "auc": fold_aucs}).to_csv(AUCS_FILE, index=False)
    
    print(f"\n[保存] {METRICS_FILE}")
    print(f"[保存] {ROC_PNG}, {DIST_PNG}, {AUCS_FILE}")


if __name__ == "__main__":
    main()