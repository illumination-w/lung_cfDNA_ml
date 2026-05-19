from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/external/cancerseek/raw")

def main():
    files = list(RAW_DIR.glob("*.xlsx")) + list(RAW_DIR.glob("*.xls")) + list(RAW_DIR.glob("*.csv"))

    if not files:
        raise FileNotFoundError(f"没有在 {RAW_DIR} 找到 xlsx/xls/csv 文件")

    for file in files:
        print("=" * 80)
        print(f"文件: {file}")

        if file.suffix.lower() in [".xlsx", ".xls"]:
            xls = pd.ExcelFile(file)
            print("Sheets:")
            for sheet in xls.sheet_names:
                print(f"  - {sheet}")
                try:
                    df = pd.read_excel(file, sheet_name=sheet, nrows=5)
                    print("    columns:", list(df.columns))
                    print("    shape preview:", df.shape)
                except Exception as e:
                    print("    读取失败:", e)
        else:
            df = pd.read_csv(file, nrows=5)
            print("columns:", list(df.columns))
            print("shape preview:", df.shape)

if __name__ == "__main__":
    main()