"""Pareto 前沿：扫 λ ∈ [0, 1] × budget ∈ {60, 90, 120, 150} 两维。"""
import pandas as pd
from src.q2_siting.optimizer_milp import solve_milp
from src.config import TABLES_DIR


def sweep_pareto(lam_grid=None, budgets=(60, 90, 120, 150), time_limit=30):
    if lam_grid is None:
        lam_grid = [round(0.1 * i, 1) for i in range(11)]
    results = []
    for budget in budgets:
        for lam in lam_grid:
            print(f"  Solving budget={budget}万, λ={lam:.2f} ...", flush=True)
            r = solve_milp(lam=lam, budget_wan=budget,
                           time_limit=time_limit, verbose=False)
            sites = [c for c, sc in r["config"].items() if sc is not None]
            results.append({
                "budget_wan": budget,
                "lam": lam,
                "coverage": round(r["coverage"], 4),
                "avg_sat": round(r["avg_sat"], 4),
                "cost_wan": r["cost_wan"],
                "n_sites": len(sites),
                "config": ",".join(f"{c}={r['config'][c]}" for c in sites),
                "status": r["status"],
            })
    return pd.DataFrame(results)


def main():
    df = sweep_pareto()
    df.to_csv(TABLES_DIR / "q2_pareto_front.csv",
              index=False, encoding="utf-8-sig")
    print("\n=== Pareto Front (multi-budget) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
