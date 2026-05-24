"""Q1.1: 5-year Markov projection of elder population by community.

State: [S=self-care, M=semi-disabled, D=disabled]
  S -> S: 1 - death_rate - self_to_semi
  S -> M: self_to_semi
  M -> M: 1 - death_rate - semi_to_disabled
  M -> D: semi_to_disabled
  D -> D: 1 - death_rate
New entrants per year: new_entrant_rate * (S + M + D), all enter as self-care.
"""
import numpy as np
import pandas as pd
from src.config import COMMUNITIES, TRANSITION, TABLES_DIR


def project_one_year(state: np.ndarray, t: dict = TRANSITION) -> np.ndarray:
    S, M, D = state
    total = S + M + D
    new_S = S * (1 - t["death_rate"] - t["self_to_semi"]) + t["new_entrant_rate"] * total
    new_M = M * (1 - t["death_rate"] - t["semi_to_disabled"]) + S * t["self_to_semi"]
    new_D = D * (1 - t["death_rate"]) + M * t["semi_to_disabled"]
    return np.array([new_S, new_M, new_D])


def project_five_years(initial_df: pd.DataFrame, years: int = 5,
                       transition: dict = TRANSITION) -> dict:
    """initial_df indexed by community with columns [self_care, semi_disabled, disabled].
    Returns {0: df0, 1: df1, ..., years: df_years}."""
    results = {0: initial_df.copy().astype(float)}
    current = initial_df.copy().astype(float)
    for y in range(1, years + 1):
        next_df = pd.DataFrame(index=current.index,
                               columns=["self_care", "semi_disabled", "disabled"],
                               dtype=float)
        for c in current.index:
            state = current.loc[c, ["self_care", "semi_disabled", "disabled"]].values.astype(float)
            next_df.loc[c] = project_one_year(state, transition)
        results[y] = next_df
        current = next_df
    return results


def main():
    from src.data.loader import load_community_basics
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    cb = load_community_basics()
    init = cb[["self_care", "semi_disabled", "disabled"]]
    forecast = project_five_years(init)

    rows = []
    for y, df in forecast.items():
        for c in df.index:
            s, m, d = df.loc[c]
            rows.append({"year": y, "community": c,
                         "self_care": int(round(s)),
                         "semi_disabled": int(round(m)),
                         "disabled": int(round(d)),
                         "total_60+": int(round(s + m + d))})
    out = pd.DataFrame(rows)
    out.to_csv(TABLES_DIR / "q1_1_population_forecast.csv",
               index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))
    return forecast


if __name__ == "__main__":
    main()
