"""
XGBoost 主模型训练
包含 GridSearchCV 进度可视化 + 每轮 boosting 训练曲线
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
    cross_val_predict
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.metrics import roc_auc_score, roc_curve

from xgboost import XGBClassifier

# =========================
# 路径配置
# =========================
# 默认使用单源数据；如需用合并后的数据，改为 X_matrix_merged.parquet
X_FILE = Path("outputs/X_matrix.parquet")
Y_FILE = Path("outputs/labels.csv")

MODEL_FILE = Path("outputs/best_xgb.joblib")
TEST_IDS_FILE = Path("outputs/test_ids.csv")
INFO_FILE = Path("outputs/train_info.json")
CV_RESULTS_FILE = Path("outputs/gridsearch_cv_results.csv")
CV_PROGRESS_PNG = Path("outputs/gridsearch_cv_progress.png")
TRAINING_CURVE_PNG = Path("outputs/xgb_training_curve.png")
XGB_EVALS_RESULT_FILE = Path("outputs/xgb_evals_result.json")

# =========================
# 训练配置
# =========================
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
FAST_MODE = True  # True: 快速调试; False: 完整搜索
XGB_VERBOSE_EVERY_N_ROUNDS = 10


def build_pipeline(scale_pos_weight: float):
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold()),
        ("select", SelectKBest(score_func=f_classif, k=300)),
        ("clf", XGBClassifier(
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=4,
            scale_pos_weight=scale_pos_weight
        ))
    ])
    return pipe


def get_param_grid():
    if FAST_MODE:
        return {
            "select__k": [100, 300],
            "clf__n_estimators": [100, 200],
            "clf__max_depth": [2, 3],
            "clf__learning_rate": [0.03, 0.05],
            "clf__subsample": [0.8],
            "clf__colsample_bytree": [0.8],
            "clf__reg_lambda": [1.0, 3.0]
        }
    else:
        return {
            "select__k": [100, 300, 500],
            "clf__n_estimators": [100, 200, 300],
            "clf__max_depth": [2, 3, 4],
            "clf__learning_rate": [0.03, 0.05, 0.1],
            "clf__subsample": [0.7, 0.9, 1.0],
            "clf__colsample_bytree": [0.5, 0.8, 1.0],
            "clf__reg_lambda": [1.0, 3.0]
        }


def plot_gridsearch_progress(grid):
    cv_df = pd.DataFrame(grid.cv_results_)
    cv_df.to_csv(CV_RESULTS_FILE, index=False)
    
    mean_scores = cv_df["mean_test_score"].values
    std_scores = cv_df["std_test_score"].values
    best_idx = int(grid.best_index_)
    
    plt.figure(figsize=(12, 5))
    plt.errorbar(np.arange(len(mean_scores)), mean_scores, yerr=std_scores,
                 fmt="o", markersize=4, alpha=0.7, ecolor="lightgray", capsize=2)
    plt.scatter(best_idx, mean_scores[best_idx], color="red", s=80,
                label=f"Best AUC={mean_scores[best_idx]:.4f}")
    plt.xlabel("Parameter combination index")
    plt.ylabel("Mean CV ROC-AUC")
    plt.title("GridSearchCV Progress")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(CV_PROGRESS_PNG, dpi=150)
    plt.close()
    print(f"[保存] {CV_PROGRESS_PNG}")


def fit_xgb_with_visible_curve(best_pipe, X_train, y_train):
    print("\n" + "=" * 70)
    print("训练可视化版 XGBoost")
    print("=" * 70)
    
    X_sub, X_val, y_sub, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=RANDOM_STATE
    )
    
    best_select = best_pipe.named_steps["select"]
    best_clf = best_pipe.named_steps["clf"]
    
    preprocessor = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold()),
        ("select", SelectKBest(score_func=f_classif, k=best_select.k))
    ])
    
    X_sub_t = preprocessor.fit_transform(X_sub, y_sub)
    X_val_t = preprocessor.transform(X_val)
    
    params = best_clf.get_params()
    params["eval_metric"] = ["auc", "logloss"]
    
    visual_clf = XGBClassifier(**params)
    
    print(f"每 {XGB_VERBOSE_EVERY_N_ROUNDS} 轮打印一次进度")
    visual_clf.fit(
        X_sub_t, y_sub,
        eval_set=[(X_sub_t, y_sub), (X_val_t, y_val)],
        verbose=XGB_VERBOSE_EVERY_N_ROUNDS
    )
    
    evals_result = visual_clf.evals_result()
    with open(XGB_EVALS_RESULT_FILE, "w") as f:
        json.dump(evals_result, f, indent=2)
    
    # 绘图
    datasets = list(evals_result.keys())
    metrics = list(evals_result[datasets[0]].keys())
    
    plt.figure(figsize=(7 * len(metrics), 5))
    for i, metric in enumerate(metrics, 1):
        plt.subplot(1, len(metrics), i)
        for ds in datasets:
            plt.plot(evals_result[ds][metric], label=f"{ds}-{metric}")
        plt.xlabel("Boosting round")
        plt.ylabel(metric)
        plt.title(f"XGBoost {metric}")
        plt.legend()
        plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(TRAINING_CURVE_PNG, dpi=150)
    plt.close()
    print(f"[保存] {TRAINING_CURVE_PNG}")
    
    return visual_clf, preprocessor, evals_result


def choose_threshold(best_estimator, X_train, y_train, cv):
    print("\n选择最佳分类阈值...")
    oof_proba = cross_val_predict(
        best_estimator, X_train, y_train,
        cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    
    train_auc = roc_auc_score(y_train, oof_proba)
    fpr, tpr, thresholds = roc_curve(y_train, oof_proba)
    youden_j = tpr - fpr
    best_threshold = float(thresholds[np.argmax(youden_j)])
    
    print(f"OOF train AUC: {train_auc:.4f}")
    print(f"Best threshold: {best_threshold:.4f}")
    return train_auc, best_threshold


def main():
    print("=" * 70)
    print("XGBoost 训练 pipeline")
    print("=" * 70)
    
    X = pd.read_parquet(X_FILE)
    y = pd.read_csv(Y_FILE, index_col=0).iloc[:, 0].astype(int)
    y = y.loc[X.index]
    
    print(f"\n数据: X={X.shape}, y={y.shape}")
    print(f"类别分布: {y.value_counts().to_dict()}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    pd.Series(X_test.index, name="sample_id").to_csv(TEST_IDS_FILE, index=False)
    
    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    scale_pos_weight = neg / max(pos, 1)
    
    pipe = build_pipeline(scale_pos_weight)
    param_grid = get_param_grid()
    
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    
    print("\n开始 GridSearchCV...")
    grid = GridSearchCV(
        pipe, param_grid,
        scoring="roc_auc", cv=cv, refit=True,
        n_jobs=-1, verbose=2, return_train_score=True
    )
    grid.fit(X_train, y_train)
    
    print(f"\nBest params: {grid.best_params_}")
    print(f"Best CV AUC: {grid.best_score_:.4f}")
    
    plot_gridsearch_progress(grid)
    
    visual_clf, visual_pre, evals = fit_xgb_with_visible_curve(
        grid.best_estimator_, X_train, y_train
    )
    
    train_auc, best_threshold = choose_threshold(
        grid.best_estimator_, X_train, y_train, cv
    )
    
    joblib.dump({
        "model": grid.best_estimator_,
        "threshold": best_threshold,
        "visual_model": visual_clf,
        "visual_preprocessor": visual_pre
    }, MODEL_FILE)
    
    info = {
        "fast_mode": FAST_MODE,
        "best_params": grid.best_params_,
        "best_cv_auc": float(grid.best_score_),
        "oof_train_auc": float(train_auc),
        "threshold": float(best_threshold),
        "train_n": len(X_train),
        "test_n": len(X_test)
    }
    with open(INFO_FILE, "w") as f:
        json.dump(info, f, indent=2)
    
    print(f"\n[保存] {MODEL_FILE}")
    print(f"[保存] {INFO_FILE}")
    print("\n训练完成！")


if __name__ == "__main__":
    main()