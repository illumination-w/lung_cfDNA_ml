"""
07b_enst_to_gene.py - ENST → Gene Symbol 转换 + CpG Context 分类
"""

from pathlib import Path
import sys
import pandas as pd
import requests
import time
import json
from tqdm import tqdm

# 添加 src 目录到 Python 路径以导入本地 utils
sys.path.insert(0, str(Path(__file__).parent))
from utils import ensure_dir, parse_genomic_bin

# =========================
# 路径配置
# =========================
ANNOTATION_FILE = Path("outputs/top_features_annotated.csv")
OUTPUT_FILE = Path("outputs/top_features_with_genes.csv")
CACHE_FILE = Path("outputs/ensembl_cache.json")
VIS_DIR = Path("outputs/visualization")

# =========================
# 配置
# =========================
ENSEMBL_SERVER = "https://rest.ensembl.org"
HEADERS = {"Content-Type": "application/json"}
REQUEST_DELAY = 0.6  # 避免被限速


def load_cache():
    if CACHE_FILE.exists():
        with open(CACHE_FILE, "r") as f:
            return json.load(f)
    return {}


def save_cache(cache):
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f, indent=2)


def ensembl_lookup(enst_id: str, cache: dict):
    """通过 Ensembl REST API 查询基因符号"""
    base_id = enst_id.split(".")[0]
    
    if base_id in cache:
        return cache[base_id]
    
    # 查询 transcript
    url = f"{ENSEMBL_SERVER}/lookup/id/{base_id}?content-type=application/json;expand=1"
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
        if r.status_code == 200:
            data = r.json()
            gene_id = data.get("Parent") or data.get("id")
            
            if gene_id:
                # 查询 gene 信息
                gene_url = f"{ENSEMBL_SERVER}/lookup/id/{gene_id}?content-type=application/json"
                gr = requests.get(gene_url, headers=HEADERS, timeout=10)
                if gr.status_code == 200:
                    gene_data = gr.json()
                    symbol = gene_data.get("display_name") or gene_data.get("id", "Unknown")
                    cache[base_id] = symbol
                    return symbol
    except Exception:
        pass
    
    cache[base_id] = "Unknown"
    return "Unknown"


def classify_cgi_context(chrom: str, start: int, end: int, cgi_df: pd.DataFrame = None):
    """简单分类：CGI / Shore / Shelf / Open Sea"""
    if cgi_df is None or len(cgi_df) == 0:
        return "Open Sea", None
    
    same_chrom = cgi_df[cgi_df["chrom"] == chrom]
    if len(same_chrom) == 0:
        return "Open Sea", None
    
    distances = same_chrom.apply(
        lambda row: max(0, max(start - row["end"], row["start"] - end)), axis=1
    )
    min_dist = distances.min()
    
    if min_dist == 0:
        return "CGI", 0
    elif min_dist <= 2000:
        return "Shore", int(min_dist)
    elif min_dist <= 4000:
        return "Shelf", int(min_dist)
    else:
        return "Open Sea", int(min_dist)


def main():
    ensure_dir(VIS_DIR)
    print("=" * 80)
    print("07b_enst_to_gene.py - ENST → Gene Symbol 转换 + CpG Context")
    print("=" * 80)
    
    if not ANNOTATION_FILE.exists():
        print(f"❌ 未找到 {ANNOTATION_FILE}，请先运行 07_annotate_genomic_bins.py")
        return
    
    df = pd.read_csv(ANNOTATION_FILE)
    cache = load_cache()
    
    print(f"\n📊 待处理特征数: {len(df)}")
    
    gene_symbols = []
    cgi_contexts = []
    distances = []
    
    for _, row in tqdm(df.iterrows(), total=len(df), desc="查询 Ensembl"):
        enst = str(row.get("nearest_gene", "")).strip()
        chrom, start, end = parse_genomic_bin(row.get("feature", ""))
        
        if enst.startswith("ENST"):
            gene = ensembl_lookup(enst, cache)
        else:
            gene = enst if enst != "nan" and enst != "" else "Intergenic"
        
        gene_symbols.append(gene)
        
        # CpG Context（简化版，实际可下载 UCSC cpgIslandExt bed 文件增强）
        if chrom and start and end:
            context, dist = classify_cgi_context(chrom, start, end)
            cgi_contexts.append(context)
            distances.append(dist)
        else:
            cgi_contexts.append("Unknown")
            distances.append(None)
        
        time.sleep(REQUEST_DELAY)
    
    df["gene_symbol"] = gene_symbols
    df["cgi_context"] = cgi_contexts
    df["distance_to_cgi_bp"] = distances
    
    # 重新排序列
    cols = ["feature", "importance", "gene_symbol", "nearest_gene", "cgi_context", 
            "distance_to_cgi_bp", "gene_relation", "in_cpg_island", "chrom", "start", "end"]
    final_cols = [c for c in cols if c in df.columns]
    df = df[final_cols]
    
    df.to_csv(OUTPUT_FILE, index=False)
    save_cache(cache)
    
    print(f"\n✅ 注释完成！结果已保存至: {OUTPUT_FILE}")
    
    # 输出 Top 15 摘要
    print("\n🏆 Top 15 带基因注释的特征：")
    summary = df.head(15)[["feature", "gene_symbol", "cgi_context", "importance"]]
    print(summary.to_string(index=False))
    
    # 统计
    print("\n📈 统计信息：")
    print(f"   可识别基因: {(df['gene_symbol'] != 'Unknown').sum()}/{len(df)}")
    print(f"   CGI/Shore/Shelf: {(df['cgi_context'].isin(['CGI','Shore','Shelf'])).sum()}/{len(df)}")
    print(f"   最常见基因: {df['gene_symbol'].value_counts().head(5).to_dict()}")
    
    print("\n" + "=" * 80)
    print("下一步推荐：")
    print("1. 查看 outputs/top_features_with_genes.csv")
    print("2. 运行 python src/09_download_geo_datasets.py 下载 GSE97932")
    print("3. 使用更新后的 02_unified_data_loader.py 合并数据")


if __name__ == "__main__":
    main()