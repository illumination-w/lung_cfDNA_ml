from pathlib import Path
import pandas as pd
import numpy as np

RAW_DIR = Path("data/external/cancerseek/raw")
OUT_DIR = Path("data/external/cancerseek/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

RAW_XLSX = RAW_DIR / "cancerseek_supplementary_tables.xlsx"


def normalize_colname(c):
    return (
        str(c)
        .strip()
        .replace("-", "_")
        .replace(" ", "_")
        .replace("/", "_")
        .replace(".", "_")
        .replace("#", "")
        .replace("(", "")
        .replace(")", "")
        .lower()
    )


def main():
    if not RAW_XLSX.exists():
        raise FileNotFoundError(
            f"找不到 {RAW_XLSX}。请把 CancerSEEK 补充表放到 data/external/cancerseek/raw/"
        )

    xls = pd.ExcelFile(RAW_XLSX)
    print("可用 sheets:", xls.sheet_names)

    # ============================================================
    # 读取 Table S4：临床特征和诊断信息
    # ============================================================
    clinical_full_df = pd.read_excel(RAW_XLSX, sheet_name="Table S4", header=2)
    
    # ============================================================
    # 读取 Table S5：突变信息
    # ============================================================
    mutation_full_df = pd.read_excel(RAW_XLSX, sheet_name="Table S5", header=2)
    
    # ============================================================
    # 读取 Table S6：蛋白标记
    # ============================================================
    protein_full_df = pd.read_excel(RAW_XLSX, sheet_name="Table S6", header=2)

    print("\nTable S4 (临床) 列名:")
    print(clinical_full_df.columns.tolist())
    
    print("\nTable S5 (突变) 列名:")
    print(mutation_full_df.columns.tolist())
    
    print("\nTable S6 (蛋白) 列名:")
    print(protein_full_df.columns.tolist())

    # ============================================================
    # 数据预处理和合并
    # ============================================================

    # 标准化列名
    clinical_full_df.columns = [normalize_colname(c) for c in clinical_full_df.columns]
    mutation_full_df.columns = [normalize_colname(c) for c in mutation_full_df.columns]
    protein_full_df.columns = [normalize_colname(c) for c in protein_full_df.columns]

    print("\n标准化后的 Table S4 列名:")
    print(clinical_full_df.columns.tolist())

    # 从 Table S4 获取基本信息
    df = clinical_full_df[["patient_id_", "age", "sex", "cancerseek_test_result"]].copy()
    df.columns = ["sample_id", "age", "sex", "diagnosis"]
    
    # label: Positive=1(癌症), Negative=0(对照)
    df["label"] = (df["diagnosis"].astype(str).str.lower() == "positive").astype(int)
    
    # 转换 sample_id 为字符串
    df["sample_id"] = df["sample_id"].astype(str)

    print(f"\n基础数据形状: {df.shape}")
    print(df.head())

    # ============================================================
    # 蛋白标记处理
    # ============================================================
    
    # 从 Table S6 获取蛋白数据
    protein_cols_mapping = {
        "ca_125_u_ml": "CA125",
        "ca19_9_u_ml": "CA19_9",
        "cea_pg_ml": "CEA",
        "hgf_pg_ml": "HGF",
        "myeloperoxidase_ng_ml": "MPO",
        "opn_pg_ml": "OPN",
        "prolactin_pg_ml": "Prolactin",
        "timp_1_pg_ml": "TIMP1",
    }
    
    # 从 Table S6 中只获取存在的列
    available_cols = [c for c in protein_cols_mapping.keys() if c in protein_full_df.columns]
    
    protein_data = protein_full_df[["patient_id_"] + available_cols].copy()
    protein_data.columns = ["sample_id"] + [protein_cols_mapping[c] for c in available_cols]
    protein_data["sample_id"] = protein_data["sample_id"].astype(str)
    
    # 合并 label
    protein_output = protein_data.merge(
        df[["sample_id", "label"]], 
        on="sample_id",
        how="left"
    )
    protein_output.to_csv(OUT_DIR / "protein_markers.csv", index=False)
    print(f"\n蛋白数据形状: {protein_output.shape}")
    print(f"保存: {OUT_DIR / 'protein_markers.csv'}")

    # ============================================================
    # 突变信息处理
    # ============================================================
    
    # 标准化突变表的列名（已在上面完成，但确保）
    mutation_full_df.columns = [normalize_colname(c) for c in mutation_full_df.columns]

    # 自动查找包含 score 的列（例如 'Ω score' 被编码为不可见字符）
    score_cols = [c for c in mutation_full_df.columns if "score" in c]
    if not score_cols:
        raise ValueError("在 Table S5 中找不到包含 'score' 的列，请检查表格列名")
    score_col = score_cols[0]

    mutation_data = mutation_full_df[["patient_id_", score_col]].copy()
    mutation_data.columns = ["sample_id", "omega_score"]
    mutation_data["sample_id"] = mutation_data["sample_id"].astype(str)
    
    # 合并 label
    mutation_output = mutation_data.merge(
        df[["sample_id", "label"]], 
        on="sample_id",
        how="left"
    )
    mutation_output.to_csv(OUT_DIR / "mutation_scores.csv", index=False)
    print(f"突变数据形状: {mutation_output.shape}")
    print(f"保存: {OUT_DIR / 'mutation_scores.csv'}")

    # ============================================================
    # 临床信息处理
    # ============================================================
    
    clinical_output = df[["sample_id", "age", "sex", "label"]].copy()
    # 删除缺失值
    clinical_output = clinical_output.dropna(subset=["age"])
    clinical_output.to_csv(OUT_DIR / "clinical_info.csv", index=False)
    print(f"临床数据形状: {clinical_output.shape}")
    print(f"保存: {OUT_DIR / 'clinical_info.csv'}")

    print("\n" + "=" * 60)
    print("数据准备完成")
    print("=" * 60)
    print(f"总样本数: {len(df)}")
    print(f"癌症: {(df['label'] == 1).sum()}")
    print(f"对照: {(df['label'] == 0).sum()}")


if __name__ == "__main__":
    main()