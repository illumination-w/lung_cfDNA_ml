"""
构建样本清单
扫描 data/raw_bed/ 下的所有 BED 文件，根据文件名前缀自动打标签
"""

from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw_bed")
OUT_FILE = Path("outputs/manifest.csv")


def normalize_sample_id(fp: Path):
    name = fp.name
    if name.endswith(".gz"):
        name = name[:-3]
    return Path(name).stem


def infer_label(sample_id: str):
    """
    根据样本 ID 推断标签
    - 文件名中包含 LC-P- 或 CRC-P- → 1 (Cancer)
    - 文件名中包含 NC-P- → 0 (Normal Control)
    - 其他 → None (过滤掉)
    """
    if "LC-P-" in sample_id or "CRC-P-" in sample_id:
        return 1
    elif "NC-P-" in sample_id:
        return 0
    else:
        return None


def main():
    print("=" * 70)
    print("构建样本清单 (manifest)")
    print("=" * 70)

    if not RAW_DIR.exists():
        print(f"错误: {RAW_DIR} 不存在")
        print(f"请将 BED 文件放入 {RAW_DIR}")
        return

    records = []
    for pattern in ("*.bed", "*.bed.gz"):
        for fp in sorted(RAW_DIR.glob(pattern)):
            sample_id = normalize_sample_id(fp)
            label = infer_label(sample_id)
            if label is None:
                print(f"  跳过: {sample_id} (无法识别标签)")
                continue
            records.append({
                "sample_id": sample_id,
                "path": str(fp),
                "label": label
            })

    if len(records) == 0:
        print("\n错误: 没有找到符合命名规则的 BED 文件")
        print("请确保文件名以 LC-P- 或 NC-P- 开头")
        return

    manifest = pd.DataFrame(records).sort_values("sample_id").reset_index(drop=True)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(OUT_FILE, index=False)

    print(f"\n[保存] {OUT_FILE}")
    print(f"\n样本总数: {len(manifest)}")
    print(f"\n类别分布:")
    print(manifest["label"].value_counts())
    print(f"\n前 5 个样本:")
    print(manifest.head())


if __name__ == "__main__":
    main()