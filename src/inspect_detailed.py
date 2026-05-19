from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/external/cancerseek/raw")
XLSX = RAW_DIR / "cancerseek_supplementary_tables.xlsx"

# 检查重要的表
for sheet_name in ["Table S4", "Table S5", "Table S6"]:
    print("=" * 80)
    print(f"检查: {sheet_name}")
    print("=" * 80)
    
    # 第2行是真正的列名
    df = pd.read_excel(XLSX, sheet_name=sheet_name, header=2, nrows=20)
    
    print(f"列名:")
    print(df.columns.tolist())
    print("\n前3行数据:")
    print(df.head(3))
    print("\n")
