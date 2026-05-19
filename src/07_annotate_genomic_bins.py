"""
Genome Annotation
将 SHAP Top 特征注释为基因名、CpG Island
使用 UCSC API
"""

from pathlib import Path
import time
import pandas as pd
import requests

TOP_FEATURES_FILE = Path("outputs/shap_top_features.csv")
ANNOTATION_OUTPUT = Path("outputs/top_features_annotated.csv")
SUMMARY_FILE = Path("outputs/annotation_summary.txt")

TOP_N = 50
GENOME = "hg38"


def parse_bin(bin_name):
    try:
        chrom, coords = bin_name.split(":")
        start, end = coords.split("-")
        return chrom, int(start), int(end)
    except:
        return None, None, None


def query_gene(chrom, start, end, flank=5000):
    url = (f"https://api.genome.ucsc.edu/getData/track?"
           f"genome={GENOME};track=knownGene;"
           f"chrom={chrom};start={max(0, start-flank)};end={end+flank}")
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            data = r.json()
            genes = data.get("knownGene", [])
            if genes:
                g = genes[0]
                return g.get("name", "Unknown"), g.get("chromStart"), g.get("chromEnd")
    except:
        pass
    return "Intergenic", None, None


def query_cgi(chrom, start, end):
    url = (f"https://api.genome.ucsc.edu/getData/track?"
           f"genome={GENOME};track=cpgIslandExt;"
           f"chrom={chrom};start={start};end={end}")
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            data = r.json()
            return len(data.get("cpgIslandExt", [])) > 0
    except:
        pass
    return False


def main():
    print("=" * 70)
    print(f"Genome Annotation (Top {TOP_N} 特征)")
    print("=" * 70)
    
    if not TOP_FEATURES_FILE.exists():
        print(f"错误: 请先运行 05_shap_explain.py")
        return
    
    top = pd.read_csv(TOP_FEATURES_FILE).head(TOP_N)
    
    results = []
    for i, row in top.iterrows():
        feature = row["feature"]
        chrom, start, end = parse_bin(feature)
        
        if chrom is None:
            continue
        
        gene, g_start, g_end = query_gene(chrom, start, end)
        in_cgi = query_cgi(chrom, start, end)
        
        results.append({
            "feature": feature,
            "shap_importance": row["mean_abs_shap"],
            "chrom": chrom,
            "start": start,
            "end": end,
            "nearest_gene": gene,
            "in_cpg_island": in_cgi
        })
        
        if (len(results)) % 10 == 0:
            print(f"  已注释 {len(results)}/{TOP_N}")
        
        time.sleep(0.3)
    
    df = pd.DataFrame(results)
    df.to_csv(ANNOTATION_OUTPUT, index=False)
    
    # 摘要
    summary = [
        "=" * 70,
        f"基因组注释摘要 (Top {TOP_N})",
        "=" * 70,
        f"\n总注释特征: {len(df)}",
        f"在 CpG Island 内: {df['in_cpg_island'].sum()}",
        f"基因内 / 附近: {(df['nearest_gene'] != 'Intergenic').sum()}",
        f"\nTop 10 重要特征:",
    ]
    for _, r in df.head(10).iterrows():
        summary.append(f"  {r['feature']} → {r['nearest_gene']} (CGI: {r['in_cpg_island']})")
    
    text = "\n".join(summary)
    print("\n" + text)
    
    with open(SUMMARY_FILE, "w") as f:
        f.write(text)
    
    print(f"\n[保存] {ANNOTATION_OUTPUT}, {SUMMARY_FILE}")


if __name__ == "__main__":
    main()