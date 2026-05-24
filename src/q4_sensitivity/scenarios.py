"""Q4: Re-solve Q2 + Q3 under parameter changes.

Scenarios:
  baseline: original parameters (budget=120, fixed×1.0, original transition)
  A: transition rates changed (growth 7→8%, S→M 4.5→5.5%, M→D 10→9.5%)
  B: daily fixed cost ×1.20
  C: budget 120→140
  D (combined): A+B+C together
"""
import copy
import pandas as pd
from src.config import (TRANSITION, BUDGET_WAN_Q2, BUDGET_WAN_Q4,
                        SCALES, COMMUNITIES, TABLES_DIR, SERVICES, BASE_PRICE)
from src.data.loader import load_community_basics
from src.q1_prediction.population import project_five_years
from src.q1_prediction.demand_constrained import constrained_demand_year5
from src.q2_siting.optimizer import find_optimal, per_service_annual_visits
from src.q3_pricing.pricing import optimize_pricing_single_station


SCENARIO_TRANSITIONS = {
    "baseline": TRANSITION,
    "A_growth": {**TRANSITION, "new_entrant_rate": 0.08,
                 "self_to_semi": 0.055, "semi_to_disabled": 0.095},
    "B_cost": TRANSITION,
    "C_budget": TRANSITION,
    "D_combined": {**TRANSITION, "new_entrant_rate": 0.08,
                   "self_to_semi": 0.055, "semi_to_disabled": 0.095},
}
SCENARIO_BUDGETS = {
    "baseline": BUDGET_WAN_Q2,
    "A_growth": BUDGET_WAN_Q2,
    "B_cost": BUDGET_WAN_Q2,
    "C_budget": BUDGET_WAN_Q4,
    "D_combined": BUDGET_WAN_Q4,
}
SCENARIO_FIXED_MULT = {
    "baseline": 1.0, "A_growth": 1.0, "B_cost": 1.20,
    "C_budget": 1.0, "D_combined": 1.20,
}
SCENARIO_LABELS = {
    "baseline": "基准",
    "A_growth": "A: 增长/转移率↑",
    "B_cost": "B: 固定成本+20%",
    "C_budget": "C: 预算→140万",
    "D_combined": "D: A+B+C 综合",
}


def run_scenario(label: str, verbose: bool = False) -> dict:
    transition = SCENARIO_TRANSITIONS[label]
    budget = SCENARIO_BUDGETS[label]
    fixed_mult = SCENARIO_FIXED_MULT[label]

    print(f"\n--- Running scenario {label} (budget={budget}, fixed×{fixed_mult}) ---")
    best = find_optimal(budget, verbose=verbose, transition=transition)

    cb = load_community_basics()
    forecast = project_five_years(cb[["self_care", "semi_disabled", "disabled"]],
                                  transition=transition)
    cd = constrained_demand_year5(forecast[5], cb["income_per_capita"])
    psv = per_service_annual_visits(best["detail"], best["config"], cd)

    pricing = {}
    for site, scale in best["config"].items():
        if scale is None:
            continue
        pricing[site] = optimize_pricing_single_station(
            scale, psv[site], fixed_cost_multiplier=fixed_mult)

    return {"label": label, "q2": best, "pricing": pricing,
            "psv": psv, "forecast_y5": forecast[5],
            "fixed_mult": fixed_mult, "budget": budget}


def main():
    scenarios = ["baseline", "A_growth", "B_cost", "C_budget", "D_combined"]
    results = {}
    for scen in scenarios:
        results[scen] = run_scenario(scen)

    # Build comparison table
    rows = []
    for label, s in results.items():
        config = s["q2"]["config"]
        sites = sorted([c for c, sc in config.items() if sc is not None])
        total_subsidy = sum(p.get("subsidy") or 0 for p in s["pricing"].values()
                            if p.get("feasible"))
        total_profit = sum(p.get("annual_profit") or 0 for p in s["pricing"].values()
                           if p.get("feasible"))
        # avg price (volume-weighted) for non-emergency
        avg_price_vs_base = []
        for site, p in s["pricing"].items():
            if not p.get("feasible"):
                continue
            for svc in SERVICES:
                if svc == "emergency":
                    continue
                avg_price_vs_base.append(p[svc] / BASE_PRICE[svc])
        avg_pr = sum(avg_price_vs_base) / max(1, len(avg_price_vs_base))
        rows.append({
            "scenario": SCENARIO_LABELS[label],
            "key": label,
            "budget_wan": s["budget"],
            "fixed_mult": s["fixed_mult"],
            "n_sites": len(sites),
            "sites": ",".join(sites),
            "scales": ",".join(config[c] for c in sites),
            "total_build_wan": s["q2"]["cost_wan"],
            "coverage": round(s["q2"]["coverage"], 4),
            "avg_satisfaction": round(s["q2"]["avg_sat"], 4),
            "total_subsidy_yuan": round(total_subsidy, 0),
            "total_profit_yuan": round(total_profit, 0),
            "avg_price_pct_of_base": round(avg_pr * 100, 2),
        })
    cmp = pd.DataFrame(rows)
    cmp.to_csv(TABLES_DIR / "q4_sensitivity_comparison.csv",
               index=False, encoding="utf-8-sig")
    print("\n\n=== Q4 Scenario Comparison ===")
    print(cmp.to_string(index=False))

    # Per-station pricing detail across scenarios
    pricing_rows = []
    for label, s in results.items():
        for site, p in s["pricing"].items():
            if not p.get("feasible"):
                continue
            for svc in SERVICES:
                pricing_rows.append({
                    "scenario": label, "site": site,
                    "scale": s["q2"]["config"][site], "service": svc,
                    "price": round(p[svc], 2), "base_price": BASE_PRICE[svc],
                })
    pd.DataFrame(pricing_rows).to_csv(TABLES_DIR / "q4_pricing_by_scenario.csv",
                                       index=False, encoding="utf-8-sig")
    return results


if __name__ == "__main__":
    main()
