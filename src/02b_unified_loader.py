"""
通用数据加载器
支持合并多种来源的甲基化数据 (BED + GEO Matrix)
"""

from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np
import GEOparse
import warnings
warnings.filterwarnings('ignore')


def normalize_sample_id(fp: Path):
    name = fp.name
    if name.endswith(".gz"):
        name = name[:-3]
    return Path(name).stem


def infer_label(sample_id: str):
    if "LC-P-" in sample_id or "CRC-P-" in sample_id:
        return 1
    elif "NC-P-" in sample_id:
        return 0
    else:
        return None

# =========================
# 路径配置
# =========================
RAW_BED_DIR = Path("data/raw_bed")
EXTERNAL_DIR = Path("data/external")
OUTPUT_DIR = Path("outputs")

MERGED_X_FILE = OUTPUT_DIR / "X_matrix_merged.parquet"
MERGED_Y_FILE = OUTPUT_DIR / "labels_merged.csv"
MERGE_LOG_FILE = OUTPUT_DIR / "merge_log.txt"
BATCH_INFO_FILE = OUTPUT_DIR / "batch_info.csv"

# =========================
# 配置
# =========================
BIN_SIZE = 500
MIN_SAMPLE_FRAC = 0.15

# 外部数据集配置
EXTERNAL_DATASETS = {
    "GSE122126": {
        "description": "cfDNA EPIC methylation",
        "platform": "EPIC",
        "cancer_keywords": ["nsclc", "lung cancer", "tumor"],
        "normal_keywords": ["normal", "control", "healthy"],
    },
    # 添加更多数据集
    # "GSE97932": {...},
}


def load_bed_as_bins(filepath: Path, bin_size=500) -> dict:
    """读取单个 BED 文件，返回 {region: methylation_value}"""
    df = pd.read_csv(filepath, sep="\t", header=None, comment="#")
    
    chrom = df.iloc[:, 0].astype(str)
    start = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    value = pd.to_numeric(df.iloc[:, -1], errors="coerce")
    
    x = pd.DataFrame({"chrom": chrom, "start": start, "value": value}).dropna()
    x["bin_start"] = (x["start"] // bin_size * bin_size).astype(int)
    x["region"] = x["chrom"] + ":" + x["bin_start"].astype(str) + "-" + (x["bin_start"] + bin_size).astype(str)
    
    return x.groupby("region")["value"].mean().to_dict()


def load_main_bed_dataset() -> tuple:
    """加载主数据集 (raw_bed/)"""
    print("\n加载主数据集 (raw_bed/)...")
    
    if not RAW_BED_DIR.exists():
        print(f"  警告: {RAW_BED_DIR} 不存在")
        return None, None, None
    
    sample_maps = {}
    labels = {}
    
    for pattern in ("*.bed", "*.bed.gz"):
        for fp in sorted(RAW_BED_DIR.glob(pattern)):
            sample_id = normalize_sample_id(fp)
            label = infer_label(sample_id)
            if label is None:
                continue

            try:
                sample_maps[sample_id] = load_bed_as_bins(fp, BIN_SIZE)
                labels[sample_id] = label
            except Exception as e:
                print(f"  错误: {sample_id} - {e}")
    
    print(f"  加载完成: {len(sample_maps)} 个样本")
    return sample_maps, labels, "main_bed"


def load_geo_dataset(gse_id: str, config: dict) -> tuple:
    """
    加载 GEO 数据集
    注意：probe-level 数据需要映射到 genomic bin，这里返回 probe-level 矩阵
    """
    print(f"\n加载 GEO 数据集: {gse_id}")
    print(f"  描述: {config['description']}")
    
    try:
        gse = GEOparse.get_GEO(
            geo=gse_id,
            destdir=str(EXTERNAL_DIR),
            silent=True
        )
    except Exception as e:
        print(f"  下载失败: {e}")
        return None, None, None
    
    # 解析样本标签
    sample_labels = {}
    for gsm_name, gsm in gse.gsms.items():
        title = gsm.metadata.get('title', [''])[0].lower()
        chars = ' '.join(gsm.metadata.get('characteristics_ch1', [])).lower()
        combined = f"{title} {chars}"
        
        is_cancer = any(kw in combined for kw in config['cancer_keywords'])
        is_normal = any(kw in combined for kw in config['normal_keywords'])
        
        if is_cancer and not is_normal:
            sample_labels[gsm_name] = 1
        elif is_normal and not is_cancer:
            sample_labels[gsm_name] = 0
    
    print(f"  有效样本: {len(sample_labels)}")
    print(f"  癌症: {sum(sample_labels.values())}, 健康: {len(sample_labels) - sum(sample_labels.values())}")
    
    if len(sample_labels) == 0:
        return None, None, None
    
    # 获取甲基化矩阵
    try:
        meth_matrix = gse.pivot_samples('VALUE')
        valid_samples = [s for s in sample_labels.keys() if s in meth_matrix.columns]
        meth_matrix = meth_matrix[valid_samples]
        
        # 转为字典格式 {sample: {probe: value}}
        sample_maps = {}
        for s in valid_samples:
            sample_maps[s] = meth_matrix[s].dropna().to_dict()
        
        labels = {s: sample_labels[s] for s in valid_samples}
        return sample_maps, labels, gse_id
    
    except Exception as e:
        print(f"  解析失败: {e}")
        return None, None, None


def merge_all_datasets():
    """合并所有数据集"""
    print("=" * 70)
    print("统一数据加载器: 合并多源数据")
    print("=" * 70)
    
    log_lines = ["合并日志", "=" * 50, ""]
    
    all_samples = {}    # {sample_id: {feature: value}}
    all_labels = {}     # {sample_id: label}
    all_batches = {}    # {sample_id: batch_name}
    region_counter = Counter()
    
    # 1. 主数据集
    main_maps, main_labels, batch_name = load_main_bed_dataset()
    if main_maps is not None:
        for s, fmap in main_maps.items():
            all_samples[s] = fmap
            all_labels[s] = main_labels[s]
            all_batches[s] = batch_name
            region_counter.update(fmap.keys())
        
        log_lines.append(f"主数据集: {len(main_maps)} 个样本")
        log_lines.append(f"  癌症: {sum(main_labels.values())}")
        log_lines.append(f"  健康: {len(main_labels) - sum(main_labels.values())}")
        log_lines.append("")
    
    # 2. 外部数据集
    for gse_id, config in EXTERNAL_DATASETS.items():
        ext_maps, ext_labels, batch = load_geo_dataset(gse_id, config)
        if ext_maps is None:
            log_lines.append(f"{gse_id}: 跳过")
            continue
        
        for s, fmap in ext_maps.items():
            all_samples[s] = fmap
            all_labels[s] = ext_labels[s]
            all_batches[s] = batch
            region_counter.update(fmap.keys())
        
        log_lines.append(f"{gse_id}: {len(ext_maps)} 个样本")
    
    print(f"\n总样本数: {len(all_samples)}")
    print(f"总候选 features: {len(region_counter)}")
    
    # 保留共同 features
    min_presence = max(2, int(len(all_samples) * MIN_SAMPLE_FRAC))
    kept_features = sorted([r for r, c in region_counter.items() if c >= min_presence])
    
    print(f"保留 features (≥{min_presence} 样本): {len(kept_features)}")
    
    # 构建 X 矩阵
    sample_ids = sorted(all_samples.keys())
    X = pd.DataFrame(index=sample_ids, columns=kept_features, dtype=float)
    kept_set = set(kept_features)
    
    for s in sample_ids:
        filtered = {k: v for k, v in all_samples[s].items() if k in kept_set}
        if filtered:
            X.loc[s, list(filtered.keys())] = list(filtered.values())
    
    y = pd.Series([all_labels[s] for s in sample_ids], index=sample_ids, name="label")
    batches = pd.Series([all_batches[s] for s in sample_ids], index=sample_ids, name="batch")
    
    # 保存
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X.to_parquet(MERGED_X_FILE)
    y.to_csv(MERGED_Y_FILE, header=True)
    batches.to_csv(BATCH_INFO_FILE, header=True)
    
    log_lines.append("")
    log_lines.append("=" * 50)
    log_lines.append(f"合并结果:")
    log_lines.append(f"  总样本: {len(y)}")
    log_lines.append(f"  总特征: {X.shape[1]}")
    log_lines.append(f"  癌症: {y.sum()}, 健康: {(1-y).sum()}")
    log_lines.append(f"  批次数: {batches.nunique()}")
    
    with open(MERGE_LOG_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    
    print(f"\n[保存] {MERGED_X_FILE}")
    print(f"[保存] {MERGED_Y_FILE}")
    print(f"[保存] {BATCH_INFO_FILE}")
    print(f"[保存] {MERGE_LOG_FILE}")
    
    print("\n下一步:")
    print("1. 运行 08_batch_correction.py 进行批次效应校正")
    print("2. 修改 03_train_xgb.py 的输入路径为合并后的文件")


if __name__ == "__main__":
    merge_all_datasets()