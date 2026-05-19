"""
SHAP 可解释性分析
找出对预测最重要的 genomic bins
"""

from pathlib import Path
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

X_FILE = Path("outputs/X_matrix.parquet")
TEST_IDS_FILE = Path("outputs/test_ids.csv")
MODEL_FILE = Path("outputs/best_xgb.joblib")
OUT_PNG = Path("outputs/shap_summary.png")
TOP_FEATURES_FILE = Path("outputs/shap_top_features.csv")


def main():
    print("=" * 70)
    print("SHAP 可解释性分析")
    print("=" * 70)
    
    X = pd.read_parquet(X_FILE)
    test_ids = pd.read_csv(TEST_IDS_FILE)["sample_id"].tolist()
    X_test = X.loc[test_ids]
    
    bundle = joblib.load(MODEL_FILE)
    pipe = bundle["model"]
    
    # 应用 Pipeline 的预处理步骤
    X_imp = pipe.named_steps["imputer"].transform(X_test)
    X_var = pipe.named_steps["var"].transform(X_imp)
    X_sel = pipe.named_steps["select"].transform(X_var)
    
    var_support = pipe.named_steps["var"].get_support()
    var_names = X.columns[var_support]
    sel_support = pipe.named_steps["select"].get_support()
    selected_names = var_names[sel_support]
    
    clf = pipe.named_steps["clf"]
    
    print(f"分析 {X_sel.shape[0]} 个样本, {X_sel.shape[1]} 个特征")
    
    try:
        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X_sel)
    except Exception as e:
        print(f"  TreeExplainer 失败: {e}")
        print("  使用 shap.Explainer(clf.predict_proba, X_sel) 作为后备")
        explainer = shap.Explainer(clf.predict_proba, X_sel)
        shap_values = explainer(X_sel)

    shap_arr = shap_values.values if hasattr(shap_values, "values") else shap_values
    if shap_arr.ndim == 3 and shap_arr.shape[2] == 2:
        shap_arr = shap_arr[:, :, 1]
    
    # SHAP Summary Plot
    plt.figure()
    shap.summary_plot(
        shap_arr, X_sel,
        feature_names=selected_names,
        max_display=20, show=False
    )
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close()
    
    # 保存 Top 特征
    import numpy as np
    mean_abs_shap = np.abs(shap_arr).mean(axis=0)
    top_df = pd.DataFrame({
        "feature": selected_names,
        "mean_abs_shap": mean_abs_shap
    }).sort_values("mean_abs_shap", ascending=False)
    top_df.to_csv(TOP_FEATURES_FILE, index=False)
    
    print(f"\n[保存] {OUT_PNG}")
    print(f"[保存] {TOP_FEATURES_FILE}")
    print(f"\nTop 10 features:")
    print(top_df.head(10).to_string())


if __name__ == "__main__":
    main()