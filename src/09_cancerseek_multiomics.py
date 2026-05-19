from pathlib import Path
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

from fusion_utils import (
    load_standard_cancerseek_data,
    evaluate_single_modality,
    nested_late_fusion_cv,
    make_cv,
    build_single_modality_model,
    manual_oof_predict_proba,
)

from sklearn.metrics import average_precision_score


OUTPUT_DIR = Path("outputs/multiomics")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


def make_simulated_cancerseek_data():
    """
    仅用于验证流程，不用于汇报结果。
    """
    np.random.seed(RANDOM_STATE)

    n_cancer = 200
    n_healthy = 200
    n_total = n_cancer + n_healthy

    labels = np.array([1] * n_cancer + [0] * n_healthy)
    sample_ids = [f"S{i:04d}" for i in range(n_total)]

    protein_names = [
        "CA125",
        "CA19_9",
        "CEA",
        "HGF",
        "MPO",
        "OPN",
        "Prolactin",
        "TIMP1",
    ]

    protein_data = {}
    for prot in protein_names:
        healthy_vals = np.random.lognormal(mean=2.0, sigma=0.5, size=n_healthy)
        cancer_vals = np.random.lognormal(
            mean=2.5 + np.random.uniform(0, 0.8),
            sigma=0.8,
            size=n_cancer,
        )
        protein_data[prot] = np.concatenate([cancer_vals, healthy_vals])

    protein_df = pd.DataFrame(protein_data, index=sample_ids)

    mutation_df = pd.DataFrame(
        {
            "omega_score": np.concatenate(
                [
                    np.random.exponential(5, n_cancer),
                    np.random.exponential(0.5, n_healthy),
                ]
            ),
            "n_mutations": np.concatenate(
                [
                    np.random.poisson(3, n_cancer),
                    np.random.poisson(0.2, n_healthy),
                ]
            ),
        },
        index=sample_ids,
    )

    clinical_df = pd.DataFrame(
        {
            "age": np.concatenate(
                [
                    np.random.normal(65, 10, n_cancer),
                    np.random.normal(60, 12, n_healthy),
                ]
            ),
            "sex": np.random.binomial(1, 0.5, n_total),
        },
        index=sample_ids,
    )

    y = pd.Series(labels, index=sample_ids, name="label")

    return {
        "protein": protein_df,
        "mutation": mutation_df,
        "clinical": clinical_df,
    }, y


def plot_auc_bar(results, out_path):
    names = list(results.keys())
    values = list(results.values())

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(range(len(names)), values)

    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("AUC")
    ax.set_title("Multi-Omics Fusion AUC Comparison")
    ax.set_xlim(0.5, 1.0)
    ax.grid(axis="x", alpha=0.3)

    for bar, val in zip(bars, values):
        ax.text(
            val + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
        )

    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_roc_curves(y, pred_dict, auc_dict, out_path):
    fig, ax = plt.subplots(figsize=(8, 7))

    for name, pred in pred_dict.items():
        fpr, tpr, _ = roc_curve(y, pred)
        ax.plot(fpr, tpr, label=f"{name} AUC={auc_dict[name]:.3f}")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="使用模拟数据，仅验证流程，不用于真实结果",
    )
    parser.add_argument(
        "--data-dir",
        default="data/external/cancerseek/processed",
        help="CancerSEEK processed 数据目录",
    )
    args = parser.parse_args()

    print("=" * 80)
    print("CancerSEEK 多模态 late fusion")
    print("=" * 80)

    if args.simulate:
        print("使用模拟数据：仅验证代码流程")
        modalities, y = make_simulated_cancerseek_data()
    else:
        print(f"读取真实 CancerSEEK 数据: {args.data_dir}")
        modalities, y = load_standard_cancerseek_data(args.data_dir)

    print("\n数据概况:")
    print(f"总样本数: {len(y)}")
    print(f"癌症: {(y == 1).sum()}")
    print(f"对照: {(y == 0).sum()}")

    for name, X in modalities.items():
        print(f"模态 {name}: {X.shape}")

    outer_cv = make_cv(n_splits=5)

    # ============================================================
    # 1. 单模态评估
    # ============================================================

    print("\n" + "=" * 60)
    print("单模态评估")
    print("=" * 60)

    single_results = {}
    single_oof = {}

    for name, X in modalities.items():
        res = evaluate_single_modality(
            X=X,
            y=y,
            model_type="xgb",
            cv=outer_cv,
        )
        single_results[name] = {
            "auc": float(res["auc"]),
            "auprc": float(res["auprc"]),
        }
        single_oof[name] = res["oof"]

        print(
            f"{name:12s} AUC={res['auc']:.4f} "
            f"AUPRC={res['auprc']:.4f}"
        )

    # ============================================================
    # 2. Early Fusion
    # ============================================================

    print("\n" + "=" * 60)
    print("Early Fusion")
    print("=" * 60)

    X_early = pd.concat(modalities.values(), axis=1)

    early_model = build_single_modality_model(model_type="xgb")
    early_oof = manual_oof_predict_proba(
        estimator=early_model,
        X=X_early,
        y=y,
        cv=outer_cv,
    )

    early_auc = roc_auc_score(y, early_oof)
    early_auprc = average_precision_score(y, early_oof)

    print(f"Early Fusion AUC={early_auc:.4f} AUPRC={early_auprc:.4f}")

    # ============================================================
    # 3. Nested Late Fusion
    # ============================================================

    print("\n" + "=" * 60)
    print("Nested Late Fusion")
    print("=" * 60)

    fusion_res = nested_late_fusion_cv(
        modalities=modalities,
        y=y,
        outer_cv=make_cv(n_splits=5),
        inner_cv=make_cv(n_splits=4),
        model_type="xgb",
    )

    late_oof = fusion_res["fusion_oof"]
    late_auc = fusion_res["fusion_auc"]
    late_auprc = fusion_res["fusion_auprc"]

    print(f"Late Fusion AUC={late_auc:.4f} AUPRC={late_auprc:.4f}")

    # ============================================================
    # 4. 保存结果
    # ============================================================

    best_single_auc = max(v["auc"] for v in single_results.values())

    results = {
        "single_modality": single_results,
        "early_fusion": {
            "auc": float(early_auc),
            "auprc": float(early_auprc),
        },
        "late_fusion": {
            "auc": float(late_auc),
            "auprc": float(late_auprc),
        },
        "improvement_over_best_single_auc": float(late_auc - best_single_auc),
        "n_samples": int(len(y)),
        "n_cancer": int((y == 1).sum()),
        "n_control": int((y == 0).sum()),
        "simulate": bool(args.simulate),
    }

    with open(OUTPUT_DIR / "multiomics_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n保存: {OUTPUT_DIR / 'multiomics_results.json'}")

    # 保存 OOF 预测
    pred_df = pd.DataFrame(index=y.index)
    pred_df["label"] = y
    for name, pred in single_oof.items():
        pred_df[f"P_{name}"] = pred
    pred_df["P_early_fusion"] = early_oof
    pred_df["P_late_fusion"] = late_oof
    pred_df.to_csv(OUTPUT_DIR / "multiomics_oof_predictions.csv")

    print(f"保存: {OUTPUT_DIR / 'multiomics_oof_predictions.csv'}")

    # 可视化
    auc_bar = {
        f"single:{name}": val["auc"]
        for name, val in single_results.items()
    }
    auc_bar["early_fusion"] = early_auc
    auc_bar["late_fusion"] = late_auc

    plot_auc_bar(
        auc_bar,
        OUTPUT_DIR / "multiomics_auc_comparison.png",
    )

    roc_preds = {
        **{f"single:{name}": pred for name, pred in single_oof.items()},
        "early_fusion": early_oof,
        "late_fusion": late_oof,
    }

    roc_aucs = {
        **{f"single:{name}": single_results[name]["auc"] for name in single_results},
        "early_fusion": early_auc,
        "late_fusion": late_auc,
    }

    plot_roc_curves(
        y=y,
        pred_dict=roc_preds,
        auc_dict=roc_aucs,
        out_path=OUTPUT_DIR / "multiomics_roc_comparison.png",
    )

    print(f"保存: {OUTPUT_DIR / 'multiomics_auc_comparison.png'}")
    print(f"保存: {OUTPUT_DIR / 'multiomics_roc_comparison.png'}")

    print("\n" + "=" * 80)
    print("完成")
    print("=" * 80)
    print(f"最佳单模态 AUC: {best_single_auc:.4f}")
    print(f"Early Fusion AUC: {early_auc:.4f}")
    print(f"Late Fusion AUC: {late_auc:.4f}")
    print(f"Late Fusion 增益: {late_auc - best_single_auc:+.4f}")


if __name__ == "__main__":
    main()