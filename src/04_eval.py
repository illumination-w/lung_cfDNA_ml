"""
测试集评估
计算 AUC、PR-AUC、Sensitivity、Specificity 等指标
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score, average_precision_score, roc_curve,
    precision_recall_curve, confusion_matrix, classification_report,
    f1_score, accuracy_score, precision_score, recall_score
)

X_FILE = Path("outputs/X_matrix.parquet")
Y_FILE = Path("outputs/labels.csv")
TEST_IDS_FILE = Path("outputs/test_ids.csv")
MODEL_FILE = Path("outputs/best_xgb.joblib")
METRICS_FILE = Path("outputs/metrics.json")
ROC_PNG = Path("outputs/roc_curve.png")
PR_PNG = Path("outputs/pr_curve.png")


def main():
    print("=" * 70)
    print("测试集评估")
    print("=" * 70)
    
    X = pd.read_parquet(X_FILE)
    y = pd.read_csv(Y_FILE, index_col=0).iloc[:, 0].astype(int)
    test_ids = pd.read_csv(TEST_IDS_FILE)["sample_id"].tolist()
    
    X_test = X.loc[test_ids]
    y_test = y.loc[test_ids]
    
    bundle = joblib.load(MODEL_FILE)
    model = bundle["model"]
    threshold = bundle["threshold"]
    
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    
    roc_auc = roc_auc_score(y_test, proba)
    pr_auc = average_precision_score(y_test, proba)
    
    cm = confusion_matrix(y_test, pred)
    tn, fp, fn, tp = cm.ravel()
    
    metrics = {
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else None,
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) > 0 else None,
        "threshold": float(threshold),
        "confusion_matrix": cm.tolist()
    }
    
    print(json.dumps(metrics, indent=2))
    print("\n" + classification_report(y_test, pred, target_names=["Healthy", "LungCancer"]))
    
    with open(METRICS_FILE, "w") as f:
        json.dump(metrics, f, indent=2)
    
    # ROC
    fpr, tpr, _ = roc_curve(y_test, proba)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ROC_PNG, dpi=150)
    plt.close()
    
    # PR
    precision, recall, _ = precision_recall_curve(y_test, proba)
    plt.figure(figsize=(5, 5))
    plt.plot(recall, precision, label=f"AP={pr_auc:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("PR Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PR_PNG, dpi=150)
    plt.close()
    
    print(f"\n[保存] {METRICS_FILE}, {ROC_PNG}, {PR_PNG}")


if __name__ == "__main__":
    main()