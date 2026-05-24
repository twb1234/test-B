"""Q3: Per-station pricing LP.

Key insight: S3 = 1.0 whenever price ≤ base_price. So to maximize price
satisfaction, all prices must be ≤ base. Within that, the LP has many
equivalent solutions — we pick prices that:
  (a) are individually free (p_j ∈ [α_min × base_j, base_j]) to allow flex
  (b) minimize a weighted-uniform-discount proxy to avoid corner solutions
      where one service hits ¥0

Concretely, we minimize Σ_j (base_j − p_j) × annual_visits_j with a soft
uniformity preference enforced by a small variance penalty. In LP form, we
add a slack representing max-min spread of discounts and minimize the
combination of total discount and spread.

Decision variables: p_j ∈ [floor, base_j] for paid services.
Constraints:
  0 ≤ (service_profit + subsidy − op_cost) / op_cost ≤ 0.08
  subsidy ≤ min(actual_visits × 2, daily_subsidy_cap × 365)
  p_j ≤ base_j  (S3 = 1.0)
  p_j ≥ DIRECT_COST_j × 0.5   (price floor — avoid pricing below half cost)
"""
import pandas as pd
import pulp
from src.config import (SERVICES, BASE_PRICE, DIRECT_COST, SCALES,
                        DEPRECIATION_YEARS, SUBSIDY_PER_PERSON, PROFIT_RATE_MAX,
                        TABLES_DIR)


def optimize_pricing_single_station(scale: str, annual_visits: dict,
                                     fixed_cost_multiplier: float = 1.0,
                                     min_price_floor_ratio: float = 0.5,
                                     uniformity_weight: float = 0.5):
    """LP per station with uniform-discount preference.

    annual_visits: {service: annual visits}
    fixed_cost_multiplier: multiplier on daily_fixed
    min_price_floor_ratio: p_j ≥ DIRECT_COST_j × this (avoid pricing way below cost)
    uniformity_weight: weight on max-min discount spread penalty (0 = none)

    Decision: p_j ∈ [floor, base_j], d_j = (base_j - p_j) / base_j (discount fraction)
    Minimize: Σ d_j × visits_j + λ × (d_max - d_min)
    """
    s = SCALES[scale]
    fixed_annual = s["daily_fixed"] * fixed_cost_multiplier * 365
    depreciation = s["build_wan"] * 10000 / DEPRECIATION_YEARS
    op_cost = fixed_annual + depreciation
    subsidy_cap = s["subsidy_cap"] * 365

    paid_services = [svc for svc in SERVICES if svc != "emergency"]
    emergency_direct_cost = annual_visits.get("emergency", 0) * DIRECT_COST["emergency"]

    prob = pulp.LpProblem(f"pricing_{scale}", pulp.LpMinimize)
    p = {svc: pulp.LpVariable(f"p_{svc}",
                              lowBound=DIRECT_COST[svc] * min_price_floor_ratio,
                              upBound=BASE_PRICE[svc])
         for svc in paid_services}
    actual_subsidy = pulp.LpVariable("subsidy", lowBound=0, upBound=subsidy_cap)
    theoretical_subsidy = sum(SUBSIDY_PER_PERSON * annual_visits[svc] for svc in paid_services)
    prob += actual_subsidy <= theoretical_subsidy

    service_profit = (sum((p[svc] - DIRECT_COST[svc]) * annual_visits[svc]
                          for svc in paid_services) - emergency_direct_cost)

    # Profit rate constraints
    prob += service_profit + actual_subsidy - op_cost >= 0
    prob += service_profit + actual_subsidy - op_cost <= PROFIT_RATE_MAX * op_cost

    # Discount uniformity: d_j = 1 - p_j / base_j, d_max ≥ d_j ≥ d_min
    d_max = pulp.LpVariable("d_max", lowBound=0, upBound=1)
    d_min = pulp.LpVariable("d_min", lowBound=0, upBound=1)
    for svc in paid_services:
        d_expr = 1 - p[svc] / BASE_PRICE[svc]
        prob += d_max >= d_expr
        prob += d_min <= d_expr

    # Objective: MAXIMIZE visit-weighted discount (= min prices = max accessibility)
    #   minimized form: -Σ d_j × w_j + λ × (d_max - d_min)
    # The uniformity term penalizes uneven discounts so we don't end up with
    # one service at ¥0 while another stays at base price.
    weights = {svc: annual_visits[svc] for svc in paid_services}
    total_visits = sum(weights.values()) or 1
    prob += (-sum((1 - p[svc] / BASE_PRICE[svc]) * weights[svc] / total_visits
                  for svc in paid_services)
             + uniformity_weight * (d_max - d_min))

    status = prob.solve(pulp.PULP_CBC_CMD(msg=False))
    feasible = (status == 1)
    if not feasible:
        return {**{svc: BASE_PRICE[svc] for svc in SERVICES},
                "feasible": False, "service_profit": None,
                "subsidy": None, "profit_rate": None, "annual_op_cost": op_cost}

    prices = {svc: round(pulp.value(p[svc]), 2) for svc in paid_services}
    prices["emergency"] = 0
    used_subsidy = pulp.value(actual_subsidy)
    realized_profit = (sum((prices[svc] - DIRECT_COST[svc]) * annual_visits[svc]
                            for svc in paid_services) - emergency_direct_cost)
    profit_rate = (realized_profit + used_subsidy - op_cost) / op_cost
    revenue = sum(prices[svc] * annual_visits[svc] for svc in SERVICES)
    direct = sum(DIRECT_COST[svc] * annual_visits[svc] for svc in SERVICES)
    return {**prices, "feasible": True,
            "service_profit": realized_profit, "subsidy": used_subsidy,
            "theoretical_subsidy": min(theoretical_subsidy, subsidy_cap),
            "profit_rate": profit_rate, "annual_op_cost": op_cost,
            "total_revenue": revenue, "total_direct_cost": direct,
            "annual_profit": realized_profit + used_subsidy - op_cost}


def main():
    from src.data.loader import load_community_basics
    from src.q1_prediction.population import project_five_years
    from src.q1_prediction.demand_constrained import constrained_demand_year5
    from src.q2_siting.optimizer import find_optimal, per_service_annual_visits

    best = find_optimal(120, verbose=False)
    config = best["config"]
    detail = best["detail"]

    cb = load_community_basics()
    forecast = project_five_years(cb[["self_care", "semi_disabled", "disabled"]])
    cd = constrained_demand_year5(forecast[5], cb["income_per_capita"])
    psv = per_service_annual_visits(detail, config, cd)

    results = {}
    for site, scale in config.items():
        if scale is None:
            continue
        visits = psv[site]
        res = optimize_pricing_single_station(scale, visits)
        results[site] = {**res, "scale": scale, "annual_visits": visits}

    # Output prices table
    rows = []
    for site, r in results.items():
        for svc in SERVICES:
            rows.append({"site": site, "scale": r["scale"], "service": svc,
                         "base_price": BASE_PRICE[svc],
                         "optimal_price": r[svc],
                         "annual_visits": int(round(r["annual_visits"][svc]))})
    pd.DataFrame(rows).to_csv(TABLES_DIR / "q3_pricing.csv",
                              index=False, encoding="utf-8-sig")

    # Output station-level summary
    rows2 = []
    for site, r in results.items():
        rows2.append({"site": site, "scale": r["scale"],
                      "feasible": r["feasible"],
                      "annual_op_cost": round(r["annual_op_cost"], 0),
                      "service_profit": round(r["service_profit"], 0)
                          if r["feasible"] else None,
                      "subsidy_used": round(r["subsidy"], 0)
                          if r["feasible"] else None,
                      "subsidy_cap": SCALES[r["scale"]]["subsidy_cap"] * 365,
                      "profit_rate": round(r["profit_rate"], 4)
                          if r["feasible"] else None,
                      "annual_profit": round(r["annual_profit"], 0)
                          if r["feasible"] else None})
    pd.DataFrame(rows2).to_csv(TABLES_DIR / "q3_station_summary.csv",
                                index=False, encoding="utf-8-sig")

    for site, r in results.items():
        print(f"\n=== Site {site} ({r['scale']}) ===")
        print(f"  feasible: {r['feasible']}")
        if r["feasible"]:
            for svc in SERVICES:
                print(f"  {svc}: ¥{r[svc]:.2f}  (base ¥{BASE_PRICE[svc]})")
            print(f"  Op cost: ¥{r['annual_op_cost']:,.0f}")
            print(f"  Service profit: ¥{r['service_profit']:,.0f}")
            print(f"  Subsidy used: ¥{r['subsidy']:,.0f} (cap ¥{SCALES[r['scale']]['subsidy_cap']*365:,.0f})")
            print(f"  Profit rate: {r['profit_rate']:.2%}")
            print(f"  Annual profit: ¥{r['annual_profit']:,.0f}")

    return results


if __name__ == "__main__":
    main()
