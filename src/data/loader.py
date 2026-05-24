"""Read Excel attachments 1-5 and return structured data."""
import pandas as pd
import numpy as np
from src.config import DATA_DIR, COMMUNITIES


def load_community_basics() -> pd.DataFrame:
    """Read 附件1 sheet1 -> DataFrame indexed by community."""
    f = DATA_DIR / "附件1：小区基础数据.xlsx"
    df = pd.read_excel(f, sheet_name="人口与老人结构", header=1)
    df.columns = ["community", "population", "elders_60",
                  "self_care", "semi_disabled", "disabled", "income_per_capita"]
    df = df.dropna(subset=["community"]).reset_index(drop=True)
    df = df.set_index("community")
    for c in df.columns:
        df[c] = pd.to_numeric(df[c])
    return df


def load_distance_matrix() -> pd.DataFrame:
    """Read 附件4 -> 10x10 distance DataFrame (rows=cols=COMMUNITIES)."""
    f = DATA_DIR / "附件4：小区间距离矩阵.xlsx"
    df = pd.read_excel(f, sheet_name=0, header=1)
    df = df.rename(columns={df.columns[0]: "community"})
    df = df.dropna(subset=["community"]).set_index("community")
    df.columns = COMMUNITIES
    return df.astype(float)


if __name__ == "__main__":
    cb = load_community_basics()
    print("=== community basics ===")
    print(cb)
    dm = load_distance_matrix()
    print("\n=== distance matrix ===")
    print(dm)
