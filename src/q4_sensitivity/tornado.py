"""Q4 衍生：单参数 ±10%/±20% 扰动扫描，输出 tornado 数据。"""
import copy
import pandas as pd
from src.config import TRANSITION, BUDGET_WAN_Q2, SCALES, TABLES_DIR


def _solve_one(transition, budget, fixed_mult, label):
    """单点求解 (复用 scenarios.run_scenario 的逻辑骨架)."""
    from src.data.loader import load_community_basics
    from src.q1_prediction.population import project_five_years
    from src.q1_prediction.demand_constrained import constrained_demand_year5
    from src.q2_siting.optimizer import find_optimal, per_service_annual_visits
    from src.q3_pricing.pricing import optimize_pricing_single_station

    cb = load_community_basics()
    forecast = project_five_years(
        cb[["self_care", "semi_disabled", "disabled"]],
        transition=transition,
    )
    cd = constrained_demand_year5(forecast[5], cb["income_per_capita"])

    saved = {k: v["daily_fixed"] for k, v in SCALES.items()}
    for k in SCALES:
        SCALES[k]["daily_fixed"] = saved[k] * fixed_mult
    try:
        best = find_optimal(budget, verbose=False, transition=transition)
    finally:
        for k in SCALES:
            SCALES[k]["daily_fixed"] = saved[k]

    psv = per_service_annual_visits(best["detail"], best["config"], cd)
    total_profit = 0
    for site, scale in best["config"].items():
        if scale is None:
            continue
        r = optimize_pricing_single_station(
            scale, psv[site], fixed_cost_multiplier=fixed_mult
        )
        if r["feasible"]:
            total_profit += r["annual_profit"]
    return {
        "label": label,
        "coverage": best["coverage"],
        "avg_sat": best["avg_sat"],
        "total_profit": total_profit,
        "n_sites": sum(1 for s in best["config"].values() if s is not None),
    }


def run_tornado():
    """对每个关键参数做 ± 扰动。"""
    base = _solve_one(TRANSITION, BUDGET_WAN_Q2, 1.0, "baseline")
    print(f"Baseline: cov={base['coverage']:.4f}, sat={base['avg_sat']:.4f}, "
          f"profit={base['total_profit']:.0f}", flush=True)
    perturbations = []

    # 1. 新增率 7% ±1pp/±2pp
    for delta_pp in [-2, -1, 1, 2]:
        t = copy.deepcopy(TRANSITION)
        t["new_entrant_rate"] = max(
            0, TRANSITION["new_entrant_rate"] + delta_pp / 100
        )
        r = _solve_one(t, BUDGET_WAN_Q2, 1.0, f"entrant_{delta_pp:+}pp")
        perturbations.append(
            {"param": "新增率", "delta": f"{delta_pp:+}pp", **r}
        )
        print(f"  entrant {delta_pp:+}pp -> cov={r['coverage']:.4f}",
              flush=True)

    # 2. 自理→半失能 4.5% ±1pp
    for delta_pp in [-1, 1]:
        t = copy.deepcopy(TRANSITION)
        t["self_to_semi"] = max(
            0, TRANSITION["self_to_semi"] + delta_pp / 100
        )
        r = _solve_one(t, BUDGET_WAN_Q2, 1.0, f"s2m_{delta_pp:+}pp")
        perturbations.append(
            {"param": "S→M", "delta": f"{delta_pp:+}pp", **r}
        )
        print(f"  S2M {delta_pp:+}pp -> cov={r['coverage']:.4f}", flush=True)

    # 3. 半失能→失能 10% ±2pp
    for delta_pp in [-2, 2]:
        t = copy.deepcopy(TRANSITION)
        t["semi_to_disabled"] = max(
            0, TRANSITION["semi_to_disabled"] + delta_pp / 100
        )
        r = _solve_one(t, BUDGET_WAN_Q2, 1.0, f"m2d_{delta_pp:+}pp")
        perturbations.append(
            {"param": "M→D", "delta": f"{delta_pp:+}pp", **r}
        )
        print(f"  M2D {delta_pp:+}pp -> cov={r['coverage']:.4f}", flush=True)

    # 4. 固定成本 ±20%
    for mult in [0.8, 1.2]:
        r = _solve_one(TRANSITION, BUDGET_WAN_Q2, mult, f"cost_x{mult}")
        perturbations.append(
            {"param": "固定成本", "delta": f"×{mult}", **r}
        )
        print(f"  cost ×{mult} -> cov={r['coverage']:.4f}", flush=True)

    # 5. 预算 ±20%
    for budget in [96, 144]:
        r = _solve_one(TRANSITION, budget, 1.0, f"budget_{budget}")
        perturbations.append(
            {"param": "预算", "delta": f"{budget}万", **r}
        )
        print(f"  budget {budget} -> cov={r['coverage']:.4f}", flush=True)

    df = pd.DataFrame(perturbations)
    df["d_coverage"] = df["coverage"] - base["coverage"]
    df["d_sat"] = df["avg_sat"] - base["avg_sat"]
    df["d_profit"] = df["total_profit"] - base["total_profit"]

    base_row = pd.DataFrame([{
        "param": "baseline", "delta": "0", **base,
        "d_coverage": 0, "d_sat": 0, "d_profit": 0,
    }])
    full = pd.concat([base_row, df], ignore_index=True)
    full.to_csv(TABLES_DIR / "q4_tornado.csv",
                index=False, encoding="utf-8-sig")
    return df, base


def main():
    df, base = run_tornado()
    print("\n=== Tornado data ===")
    print(df.to_string())


if __name__ == "__main__":
    main()
