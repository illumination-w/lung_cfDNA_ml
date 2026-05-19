from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

PRED_PATH = Path("outputs/multiomics/multiomics_oof_predictions.csv")
OUT_PATH = Path("outputs/multiomics/bootstrap_metrics.csv")

RANDOM_STATE = 42
N_BOOTSTRAP = 2000


def bootstrap_ci(y, pred, metric_func, n_bootstrap=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    scores = []

    y = np.asarray(y)
    pred = np.asarray(pred)

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)

        # 避免某次 bootstrap 只有一个类别
        if len(np.unique(y[idx])) < 2:
            continue

        score = metric_func(y[idx], pred[idx])
        scores.append(score)

    lower = np.percentile(scores, 2.5)
    upper = np.percentile(scores, 97.5)
    mean = np.mean(scores)

    return mean, lower, upper


def main():
    df = pd.read_csv(PRED_PATH)

    if "label" not in df.columns:
        raise ValueError("缺少 label 列")

    y = df["label"].astype(int).values

    pred_cols = [c for c in df.columns if c.startswith("P_")]

    rows = []

    for col in pred_cols:
        pred = df[col].values

        auc = roc_auc_score(y, pred)
        auprc = average_precision_score(y, pred)

        auc_mean, auc_low, auc_high = bootstrap_ci(
            y, pred, roc_auc_score, N_BOOTSTRAP, RANDOM_STATE
        )
        auprc_mean, auprc_low, auprc_high = bootstrap_ci(
            y, pred, average_precision_score, N_BOOTSTRAP, RANDOM_STATE + 1
        )

        rows.append({
            "model": col,
            "auc": auc,
            "auc_ci_low": auc_low,
            "auc_ci_high": auc_high,
            "auprc": auprc,
            "auprc_ci_low": auprc_low,
            "auprc_ci_high": auprc_high,
        })

    out = pd.DataFrame(rows)
    out.to_csv(OUT_PATH, index=False)

    print(out)
    print(f"保存: {OUT_PATH}")


if __name__ == "__main__":
    main()