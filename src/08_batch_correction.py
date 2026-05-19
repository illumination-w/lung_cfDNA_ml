"""
Batch Effect Correction
对合并后的数据做批次效应校正 (ComBat 风格)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

X_FILE = Path("outputs/X_matrix_merged.parquet")
Y_FILE = Path("outputs/labels_merged.csv")
BATCH_FILE = Path("outputs/batch_info.csv")

X_OUT = Path("outputs/X_matrix_corrected.parquet")
PCA_BEFORE_PNG = Path("outputs/pca_before_correction.png")
PCA_AFTER_PNG = Path("outputs/pca_after_correction.png")


def simple_combat(X, batches):
    """
    简化版 ComBat:
    对每个特征，去除批次均值差异
    更严谨的实现请使用 inmoose.pycombat 或 R 的 sva 包
    """
    X_corrected = X.copy()
    
    for batch in batches.unique():
        batch_mask = (batches == batch)
        if batch_mask.sum() < 2:
            continue
        
        # 计算批次均值
        batch_mean = X.loc[batch_mask].mean(axis=0)
        global_mean = X.mean(axis=0)
        
        # 减去批次偏差
        X_corrected.loc[batch_mask] = X.loc[batch_mask] - batch_mean + global_mean
    
    return X_corrected


def plot_pca(X, batches, labels, title, save_path):
    # 填充缺失值
    X_filled = X.fillna(X.median())
    
    pca = PCA(n_components=2)
    pcs = pca.fit_transform(X_filled)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 按批次着色
    for batch in batches.unique():
        mask = (batches == batch)
        axes[0].scatter(pcs[mask, 0], pcs[mask, 1], label=batch, alpha=0.6)
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    axes[0].set_title(f"{title} - by Batch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # 按标签着色
    for label_val, label_name in [(0, "Healthy"), (1, "Cancer")]:
        mask = (labels == label_val)
        axes[1].scatter(pcs[mask, 0], pcs[mask, 1], label=label_name, alpha=0.6)
    axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    axes[1].set_title(f"{title} - by Label")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    print("=" * 70)
    print("Batch Effect Correction")
    print("=" * 70)
    
    if not X_FILE.exists():
        print(f"错误: 请先运行 02b_unified_loader.py 生成合并数据")
        return
    
    X = pd.read_parquet(X_FILE)
    y = pd.read_csv(Y_FILE, index_col=0).iloc[:, 0].astype(int)
    batches = pd.read_csv(BATCH_FILE, index_col=0).iloc[:, 0]
    
    common = X.index.intersection(y.index).intersection(batches.index)
    X = X.loc[common]
    y = y.loc[common]
    batches = batches.loc[common]
    
    print(f"\n数据: {X.shape}")
    print(f"批次分布:\n{batches.value_counts()}")
    
    # 校正前 PCA
    print("\n绘制校正前 PCA...")
    plot_pca(X, batches, y, "Before Correction", PCA_BEFORE_PNG)
    
    # 校正
    print("\n执行批次效应校正...")
    X_corrected = simple_combat(X, batches)
    
    # 校正后 PCA
    print("绘制校正后 PCA...")
    plot_pca(X_corrected, batches, y, "After Correction", PCA_AFTER_PNG)
    
    X_corrected.to_parquet(X_OUT)
    print(f"\n[保存] {X_OUT}")
    print(f"[保存] {PCA_BEFORE_PNG}, {PCA_AFTER_PNG}")
    
    print("\n下一步: 修改 03_train_xgb.py 的 X_FILE 为 X_matrix_corrected.parquet")


if __name__ == "__main__":
    main()