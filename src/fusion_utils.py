from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier


RANDOM_STATE = 42


def build_single_modality_model(model_type="xgb"):
    """
    单模态模型。
    小样本优先用浅层 XGBoost 或 Logistic Regression。
    """
    if model_type == "xgb":
        clf = XGBClassifier(
            n_estimators=100,
            max_depth=2,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            reg_alpha=1.0,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            verbosity=0,
            n_jobs=-1,
        )
    elif model_type == "lr":
        clf = LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError(f"未知 model_type: {model_type}")

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ]
    )


def make_cv(n_splits=5):
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )


def manual_oof_predict_proba(estimator, X, y, cv):
    """
    手写 OOF 预测，避免 cross_val_predict 在 repeated CV 下的问题。
    这里假设每个样本只预测一次；如果你传入的是普通 StratifiedKFold 就没问题。
    """
    if isinstance(y, pd.Series):
        y_values = y.values
    else:
        y_values = np.asarray(y)

    oof = np.zeros(len(y_values), dtype=float)

    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y_values), start=1):
        model = clone(estimator)

        if hasattr(X, "iloc"):
            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]
        else:
            X_train = X[train_idx]
            X_test = X[test_idx]

        y_train = y_values[train_idx]

        model.fit(X_train, y_train)
        oof[test_idx] = model.predict_proba(X_test)[:, 1]

    return oof


def evaluate_single_modality(X, y, model_type="xgb", cv=None):
    if cv is None:
        cv = make_cv()

    model = build_single_modality_model(model_type=model_type)
    oof = manual_oof_predict_proba(model, X, y, cv)
    auc = roc_auc_score(y, oof)
    auprc = average_precision_score(y, oof)

    return {
        "oof": oof,
        "auc": auc,
        "auprc": auprc,
    }


def nested_late_fusion_cv(modalities, y, outer_cv=None, inner_cv=None, model_type="xgb"):
    """
    更严谨的 late fusion 评估。

    outer loop:
      留出测试 fold 评估最终融合模型。

    inner loop:
      在 outer train 内生成各模态 OOF 预测，用来训练 meta learner。

    这样可以避免把测试 fold 信息泄漏进 meta learner。
    """
    if outer_cv is None:
        outer_cv = make_cv(n_splits=5)
    if inner_cv is None:
        inner_cv = make_cv(n_splits=4)

    if isinstance(y, pd.Series):
        y_values = y.values
        sample_index = y.index
    else:
        y_values = np.asarray(y)
        sample_index = pd.RangeIndex(len(y_values))

    final_oof = np.zeros(len(y_values), dtype=float)
    base_test_oof = {name: np.zeros(len(y_values), dtype=float) for name in modalities}

    for outer_fold, (train_idx, test_idx) in enumerate(outer_cv.split(np.zeros(len(y_values)), y_values), start=1):
        print(f"Outer fold {outer_fold}")

        y_train = y_values[train_idx]
        y_test = y_values[test_idx]

        meta_train = pd.DataFrame(index=sample_index[train_idx])
        meta_test = pd.DataFrame(index=sample_index[test_idx])

        for name, X in modalities.items():
            base_model = build_single_modality_model(model_type=model_type)

            X_train = X.iloc[train_idx] if hasattr(X, "iloc") else X[train_idx]
            X_test = X.iloc[test_idx] if hasattr(X, "iloc") else X[test_idx]

            # inner OOF on outer train
            inner_oof = manual_oof_predict_proba(
                estimator=base_model,
                X=X_train,
                y=y_train,
                cv=inner_cv,
            )

            meta_train[f"P_{name}"] = inner_oof

            # fit base model on full outer train, predict outer test
            fitted_base = clone(base_model)
            fitted_base.fit(X_train, y_train)
            test_pred = fitted_base.predict_proba(X_test)[:, 1]

            meta_test[f"P_{name}"] = test_pred
            base_test_oof[name][test_idx] = test_pred

        meta_model = LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
        meta_model.fit(meta_train, y_train)
        final_oof[test_idx] = meta_model.predict_proba(meta_test)[:, 1]

    fusion_auc = roc_auc_score(y_values, final_oof)
    fusion_auprc = average_precision_score(y_values, final_oof)

    return {
        "fusion_oof": final_oof,
        "fusion_auc": fusion_auc,
        "fusion_auprc": fusion_auprc,
        "base_test_oof": base_test_oof,
    }


def load_standard_cancerseek_data(data_path="data/external/cancerseek/processed"):
    """
    读取整理后的 CancerSEEK 标准 CSV。
    """
    data_dir = Path(data_path)

    protein_path = data_dir / "protein_markers.csv"
    mutation_path = data_dir / "mutation_scores.csv"
    clinical_path = data_dir / "clinical_info.csv"

    for p in [protein_path, mutation_path, clinical_path]:
        if not p.exists():
            raise FileNotFoundError(f"找不到 {p}，请先运行 src/data/02_prepare_cancerseek.py")

    protein = pd.read_csv(protein_path)
    mutation = pd.read_csv(mutation_path)
    clinical = pd.read_csv(clinical_path)

    for name, df in {
        "protein": protein,
        "mutation": mutation,
        "clinical": clinical,
    }.items():
        if "sample_id" not in df.columns:
            raise ValueError(f"{name} 缺少 sample_id 列")
        if "label" not in df.columns:
            raise ValueError(f"{name} 缺少 label 列")

    # 只保留三个模态都有的样本
    common = set(protein["sample_id"]) & set(mutation["sample_id"]) & set(clinical["sample_id"])
    common = sorted(list(common))

    protein = protein[protein["sample_id"].isin(common)].copy()
    mutation = mutation[mutation["sample_id"].isin(common)].copy()
    clinical = clinical[clinical["sample_id"].isin(common)].copy()

    protein = protein.set_index("sample_id").sort_index()
    mutation = mutation.set_index("sample_id").sort_index()
    clinical = clinical.set_index("sample_id").sort_index()

    # 检查 label 是否一致
    y1 = protein["label"].astype(int)
    y2 = mutation["label"].astype(int)
    y3 = clinical["label"].astype(int)

    if not y1.equals(y2) or not y1.equals(y3):
        raise ValueError("三个文件中的 label 不一致，请检查 sample_id 对齐问题")

    y = y1.copy()

    # 删除 label
    X_protein = protein.drop(columns=["label"])
    X_mutation = mutation.drop(columns=["label"])
    X_clinical = clinical.drop(columns=["label"])

    # 防止明显泄漏列进入 clinical
    leak_keywords = ["stage", "cancer_type", "tumor_type", "diagnosis", "case_control"]
    for col in X_clinical.columns:
        lower = col.lower()
        if any(k in lower for k in leak_keywords):
            raise ValueError(
                f"clinical 中发现疑似泄漏列: {col}。请从 clinical_info.csv 删除它。"
            )

    # 简单处理 sex
    if "sex" in X_clinical.columns:
        X_clinical["sex"] = (
            X_clinical["sex"]
            .astype(str)
            .str.lower()
            .map({"m": 1, "male": 1, "f": 0, "female": 0})
        )

    modalities = {
        "protein": X_protein,
        "mutation": X_mutation,
        "clinical": X_clinical,
    }

    return modalities, y