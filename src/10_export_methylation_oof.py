from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.base import clone
import joblib

OUTPUT_DIR = Path("outputs/methylation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


def main():
    # 根据你当前项目实际路径修改
    X = pd.read_parquet("outputs/X_matrix.parquet")
    y = pd.read_csv("outputs/labels.csv", index_col=0).iloc[:, 0].astype(int)

    # 确保 index 是 sample_id
    X = X.sort_index()
    y = y.loc[X.index]

    bundle = joblib.load("outputs/best_xgb.joblib")

    # 这里假设 bundle["model"] 是完整 pipeline 或 sklearn/xgb 模型
    base_model = bundle["model"]

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    oof = np.zeros(len(y), dtype=float)

    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
        print(f"Fold {fold}")

        model = clone(base_model)

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]
        y_train = y.iloc[train_idx]

        model.fit(X_train, y_train)
        oof[test_idx] = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y, oof)
    print(f"Methylation OOF AUC = {auc:.4f}")

    out = pd.DataFrame(
        {
            "sample_id": X.index.astype(str),
            "label": y.values,
            "P_methylation": oof,
        }
    )

    out.to_csv(OUTPUT_DIR / "methylation_oof_predictions.csv", index=False)
    print(f"保存: {OUTPUT_DIR / 'methylation_oof_predictions.csv'}")
    print(base_model)


if __name__ == "__main__":
    main()