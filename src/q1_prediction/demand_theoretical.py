"""Q1.2: Theoretical demand at end of year 5 (no consumption constraint).

Per community × service × elder_type: demand = count × monthly_freq.
"""
import pandas as pd
from src.config import SERVICES, ELDER_TYPES, MONTHLY_DEMAND, TABLES_DIR


def theoretical_demand(year5_df: pd.DataFrame) -> pd.DataFrame:
    """year5_df indexed by community with columns [self_care, semi_disabled, disabled].
    Returns long-format DataFrame: community, service, elder_type, demand_per_month."""
    rows = []
    for c in year5_df.index:
        for svc in SERVICES:
            for i, et in enumerate(ELDER_TYPES):
                count = year5_df.loc[c, et]
                freq = MONTHLY_DEMAND[svc][i]
                rows.append({"community": c, "service": svc, "elder_type": et,
                             "demand_per_month": int(round(count * freq))})
    return pd.DataFrame(rows)


def main():
    from src.data.loader import load_community_basics
    from src.q1_prediction.population import project_five_years

    cb = load_community_basics()
    init = cb[["self_care", "semi_disabled", "disabled"]]
    forecast = project_five_years(init)
    y5 = forecast[5]
    out = theoretical_demand(y5)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(TABLES_DIR / "q1_2_theoretical_demand.csv",
               index=False, encoding="utf-8-sig")

    pivot = out.pivot_table(index=["community", "service"], columns="elder_type",
                            values="demand_per_month", fill_value=0)
    pivot = pivot[ELDER_TYPES]  # reorder columns
    pivot["total"] = pivot.sum(axis=1)
    pivot.to_csv(TABLES_DIR / "q1_2_theoretical_demand_pivot.csv",
                 encoding="utf-8-sig")
    print(pivot.to_string())
    return out


if __name__ == "__main__":
    main()
