"""
BED → 样本 × 特征矩阵
按固定基因组 bin (500bp) 聚合甲基化值
"""

from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np

MANIFEST_FILE = Path("outputs/manifest.csv")
X_OUT = Path("outputs/X_matrix.parquet")
Y_OUT = Path("outputs/labels.csv")

BIN_SIZE = 500
MIN_SAMPLE_FRAC = 0.10


def read_bed_as_binned_features(fp, bin_size=500):
    """
    读取 BED 文件并按 bin 聚合
    假设 BED 至少 4 列: chrom, start, end, ..., value (最后一列)
    """
    df = pd.read_csv(fp, sep="\t", header=None, comment="#")

    if df.shape[1] < 4:
        raise ValueError(f"{fp} 列数少于 4")

    chrom = df.iloc[:, 0].astype(str)
    start = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    value = pd.to_numeric(df.iloc[:, -1], errors="coerce")

    x = pd.DataFrame({
        "chrom": chrom,
        "start": start,
        "value": value
    }).dropna()

    x["bin_start"] = (x["start"] // bin_size).astype(int) * bin_size
    x["bin_end"] = x["bin_start"] + bin_size
    x["region"] = (
        x["chrom"] + ":" +
        x["bin_start"].astype(str) + "-" +
        x["bin_end"].astype(str)
    )

    return x.groupby("region", as_index=False)["value"].mean()


def main():
    print("=" * 70)
    print("BED → 特征矩阵")
    print("=" * 70)

    manifest = pd.read_csv(MANIFEST_FILE)
    print(f"加载 manifest: {len(manifest)} 个样本")

    sample_feature_maps = {}
    region_counter = Counter()

    for i, row in manifest.iterrows():
        sample_id = row["sample_id"]
        path = row["path"]

        try:
            feat = read_bed_as_binned_features(path, bin_size=BIN_SIZE)
            feat_map = dict(zip(feat["region"], feat["value"]))
            sample_feature_maps[sample_id] = feat_map
            region_counter.update(feat_map.keys())

            if (i + 1) % 10 == 0:
                print(f"  已处理 {i+1}/{len(manifest)} 个样本")
        except Exception as e:
            print(f"  错误处理 {sample_id}: {e}")

    min_presence = max(2, int(np.ceil(len(manifest) * MIN_SAMPLE_FRAC)))
    kept_regions = sorted([r for r, c in region_counter.items() if c >= min_presence])

    print(f"\n总候选 regions: {len(region_counter)}")
    print(f"保留 regions (≥{min_presence} 样本): {len(kept_regions)}")

    X = pd.DataFrame(index=manifest["sample_id"], columns=kept_regions, dtype=float)
    kept_set = set(kept_regions)

    for sample_id, feat_map in sample_feature_maps.items():
        filtered = {k: v for k, v in feat_map.items() if k in kept_set}
        if filtered:
            X.loc[sample_id, list(filtered.keys())] = list(filtered.values())

    y = manifest.set_index("sample_id")["label"].loc[X.index]

    X_OUT.parent.mkdir(parents=True, exist_ok=True)
    X.to_parquet(X_OUT)
    y.to_csv(Y_OUT, header=True)

    print(f"\n[保存] {X_OUT} (shape={X.shape})")
    print(f"[保存] {Y_OUT}")
    print(f"\n类别分布: {y.value_counts().to_dict()}")


if __name__ == "__main__":
    main()