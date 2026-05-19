from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve

PRED_PATH = Path("outputs/multiomics/multiomics_oof_predictions.csv")
OUT_PATH = Path("outputs/multiomics/sensitivity_at_specificity.csv")


def sensitivity_at_specificity(y, pred, target_specificity=0.95):
    fpr, tpr, thresholds = roc_curve(y, pred)
    specificity = 1 - fpr

    valid = specificity >= target_specificity

    if not valid.any():
        return {
            "target_specificity": target_specificity,
            "sensitivity": np.nan,
            "threshold": np.nan,
            "actual_specificity": np.nan,
        }

    # 在满足 specificity >= target 的点中，选 sensitivity 最大的
    idx_candidates = np.where(valid)[0]
    best_idx = idx_candidates[np.argmax(tpr[idx_candidates])]

    return {
        "target_specificity": target_specificity,
        "sensitivity": tpr[best_idx],
        "threshold": thresholds[best_idx],
        "actual_specificity": specificity[best_idx],
    }


def main():
    df = pd.read_csv(PRED_PATH)
    y = df["label"].astype(int).values

    pred_cols = [c for c in df.columns if c.startswith("P_")]

    rows = []

    for col in pred_cols:
        pred = df[col].values

        for spec in [0.90, 0.95, 0.99]:
            res = sensitivity_at_specificity(y, pred, spec)
            rows.append({
                "model": col,
                **res,
            })

    out = pd.DataFrame(rows)
    out.to_csv(OUT_PATH, index=False)

    print(out)
    print(f"保存: {OUT_PATH}")


if __name__ == "__main__":
    main()