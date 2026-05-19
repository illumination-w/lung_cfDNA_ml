from pathlib import Path
import pandas as pd
import re

PROC_DIR = Path("data/external/cancerseek/processed")

files = {
    'protein': PROC_DIR / 'protein_markers.csv',
    'mutation': PROC_DIR / 'mutation_scores.csv',
    'clinical': PROC_DIR / 'clinical_info.csv',
}

def clean_df_numeric(df, exclude_cols=None):
    if exclude_cols is None:
        exclude_cols = []
    for col in df.columns:
        if col in exclude_cols:
            continue
        # convert all values to string, remove non-numeric characters except . - E e +
        s = df[col].astype(str)
        s_clean = s.str.replace(r"[^0-9eE+\-\.]+", "", regex=True)
        df[col] = pd.to_numeric(s_clean, errors='coerce')
    return df


def main():
    print('清理 processed 目录中的数值列...')

    # protein
    pfile = files['protein']
    if pfile.exists():
        p = pd.read_csv(pfile)
        print(f'读取 {pfile}，形状 {p.shape}')
        p_cols = [c for c in p.columns if c.lower() not in ['sample_id','label']]
        p = clean_df_numeric(p, exclude_cols=['sample_id','label'])
        print('处理后各列非空计数:')
        print(p[p_cols].notnull().sum())
        p.to_csv(pfile, index=False)
        print(f'已覆盖保存 {pfile}')
    else:
        print(f'未找到 {pfile}')

    # mutation
    mfile = files['mutation']
    if mfile.exists():
        m = pd.read_csv(mfile)
        print(f'读取 {mfile}，形状 {m.shape}')
        m = clean_df_numeric(m, exclude_cols=['sample_id','label'])
        print('处理后各列非空计数:')
        print(m[[c for c in m.columns if c.lower() not in ['sample_id','label']]].notnull().sum())
        m.to_csv(mfile, index=False)
        print(f'已覆盖保存 {mfile}')
    else:
        print(f'未找到 {mfile}')

    # clinical - 尝试把 age 转为数值
    cfile = files['clinical']
    if cfile.exists():
        c = pd.read_csv(cfile)
        print(f'读取 {cfile}，形状 {c.shape}')
        if 'age' in [col.lower() for col in c.columns]:
            # preserve original case
            age_col = [col for col in c.columns if col.lower()=='age'][0]
            c[age_col] = pd.to_numeric(c[age_col], errors='coerce')
            print('age 非空计数:', c[age_col].notnull().sum())
        c.to_csv(cfile, index=False)
        print(f'已覆盖保存 {cfile}')
    else:
        print(f'未找到 {cfile}')

    print('清理完成')

if __name__ == '__main__':
    main()
