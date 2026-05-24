"""Q1.3: Demand under per-elder monthly consumption cap.

For each (community, elder_type):
  theoretical_cost = Σ_svc demand_per_person[svc] × base_price[svc]
    (emergency is free, excluded from cap calc)
  cap = income × ratio[elder_type]
  if theoretical > cap: scale down all paid services proportionally, floor to int
"""
import numpy as np
import pandas as pd
from src.config import (SERVICES, ELDER_TYPES, MONTHLY_DEMAND,
                        BASE_PRICE, CONSUMPTION_RATIO, TABLES_DIR)


def per_person_constrained_demand(income: float, elder_type: str) -> dict:
    """Per-person monthly visits after consumption-cap scaling and flooring."""
    et_idx = ELDER_TYPES.index(elder_type)
    raw = {svc: MONTHLY_DEMAND[svc][et_idx] for svc in SERVICES}
    paid_cost = sum(raw[svc] * BASE_PRICE[svc]
                    for svc in SERVICES if svc != "emergency")
    cap = income * CONSUMPTION_RATIO[elder_type]
    if paid_cost <= cap or paid_cost == 0:
        return {svc: int(np.floor(raw[svc])) for svc in SERVICES}
    scale = cap / paid_cost
    out = {}
    for svc in SERVICES:
        if svc == "emergency":
            out[svc] = int(np.floor(raw[svc]))
        else:
            out[svc] = int(np.floor(raw[svc] * scale))
    return out


def constrained_demand_year5(year5_df: pd.DataFrame,
                              income_series: pd.Series) -> pd.DataFrame:
    """Returns long format: community, service, elder_type,
    per_person_freq, demand_per_month."""
    rows = []
    for c in year5_df.index:
        income = income_series.loc[c]
        for et in ELDER_TYPES:
            per = per_person_constrained_demand(income, et)
            count = year5_df.loc[c, et]
            for svc in SERVICES:
                rows.append({"community": c, "service": svc, "elder_type": et,
                             "per_person_freq": per[svc],
                             "demand_per_month": int(round(count * per[svc]))})
    return pd.DataFrame(rows)


def main():
    from src.data.loader import load_community_basics
    from src.q1_prediction.population import project_five_years
    cb = load_community_basics()
    forecast = project_five_years(cb[["self_care", "semi_disabled", "disabled"]])
    out = constrained_demand_year5(forecast[5], cb["income_per_capita"])
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(TABLES_DIR / "q1_3_constrained_demand.csv",
               index=False, encoding="utf-8-sig")
    pivot = out.pivot_table(index=["community", "service"], columns="elder_type",
                            values="demand_per_month", fill_value=0)
    pivot = pivot[ELDER_TYPES]
    pivot["total"] = pivot.sum(axis=1)
    pivot.to_csv(TABLES_DIR / "q1_3_constrained_demand_pivot.csv",
                 encoding="utf-8-sig")
    print(pivot.to_string())

    # Also show per-person scaling per community/type
    scaling = []
    for c in cb.index:
        income = cb.loc[c, "income_per_capita"]
        for et in ELDER_TYPES:
            per = per_person_constrained_demand(income, et)
            raw_cost = sum(MONTHLY_DEMAND[svc][ELDER_TYPES.index(et)] * BASE_PRICE[svc]
                           for svc in SERVICES if svc != "emergency")
            cap = income * CONSUMPTION_RATIO[et]
            scaled = raw_cost <= cap
            scaling.append({"community": c, "elder_type": et, "income": income,
                            "cap": cap, "raw_cost": raw_cost,
                            "constrained": not scaled,
                            "scale_factor": round(min(1.0, cap/raw_cost), 4)})
    pd.DataFrame(scaling).to_csv(TABLES_DIR / "q1_3_scaling_factors.csv",
                                  index=False, encoding="utf-8-sig")
    return out


if __name__ == "__main__":
    main()
