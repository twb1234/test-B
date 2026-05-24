"""Q2 optimizer: enumerate feasible configurations, score by weighted coverage + satisfaction."""
import pandas as pd
import time
from src.config import (COMMUNITIES, TABLES_DIR, SCALES, BASE_PRICE, DIRECT_COST,
                        SERVICES, DEPRECIATION_YEARS, SUBSIDY_PER_PERSON)
from src.q2_siting.enumerator import enumerate_feasible_configs
from src.q2_siting.assignment import solve_assignment, daily_demand_per_community


def evaluate(config, distance_df, daily_demand, elder_counts, coverage_weight=0.5):
    """Compute realistic coverage and weighted satisfaction.

    If a station is overloaded (util > 1), only capacity-fraction of each
    assigned community's elders is served (proportional rationing).
    """
    res = solve_assignment(config, distance_df, daily_demand)
    served_frac = {c: 0.0 for c in COMMUNITIES}
    for site, util in res["utilization"].items():
        assigned = [c for c, s in res["assign"].items() if s == site]
        cap_frac = min(1.0, 1.0 / util) if util > 0 else 1.0
        for c in assigned:
            served_frac[c] = cap_frac
    total = elder_counts.sum()
    covered = sum(elder_counts.loc[c] * served_frac[c] for c in COMMUNITIES)
    coverage = covered / total
    # Avg satisfaction weighted by served elders (only those actually served)
    served_total = sum(elder_counts.loc[c] * served_frac[c] for c in COMMUNITIES)
    if served_total > 0:
        sat_sum = sum(res["satisfaction"][c] * elder_counts.loc[c] * served_frac[c]
                      for c in COMMUNITIES)
        avg_sat = sat_sum / served_total
    else:
        avg_sat = 0.0
    feasible_capacity = all(u <= 1.0 for u in res["utilization"].values())
    score = coverage_weight * coverage + (1 - coverage_weight) * avg_sat
    return {"coverage": coverage, "avg_sat": avg_sat, "score": score,
            "feasible_capacity": feasible_capacity, "served_frac": served_frac,
            "detail": res}


def find_optimal(budget_wan=120, coverage_weight=0.5, verbose=True,
                 transition=None):
    from src.data.loader import load_community_basics, load_distance_matrix
    from src.q1_prediction.population import project_five_years
    from src.q1_prediction.demand_constrained import constrained_demand_year5
    from src.config import TRANSITION
    if transition is None:
        transition = TRANSITION

    cb = load_community_basics()
    dm = load_distance_matrix()
    forecast = project_five_years(cb[["self_care", "semi_disabled", "disabled"]],
                                  transition=transition)
    cd = constrained_demand_year5(forecast[5], cb["income_per_capita"])
    daily = daily_demand_per_community(cd)
    elder_counts = forecast[5].sum(axis=1)

    best = None
    n = 0
    t0 = time.time()
    for config, cost in enumerate_feasible_configs(budget_wan):
        ev = evaluate(config, dm, daily, elder_counts, coverage_weight)
        n += 1
        if best is None or ev["score"] > best["score"]:
            best = {**ev, "config": config, "cost_wan": cost}
        if verbose and n % 5000 == 0:
            print(f"  evaluated {n}, best score: {best['score']:.4f}, "
                  f"cov: {best['coverage']:.3f}, sat: {best['avg_sat']:.3f}, "
                  f"feas: {best['feasible_capacity']}")
    if verbose:
        print(f"\nTotal evaluated: {n} in {time.time()-t0:.1f}s")
        print(f"Best config: {best['config']}")
        print(f"Cost: {best['cost_wan']} 万")
        print(f"Coverage: {best['coverage']:.4f}, "
              f"Avg Sat: {best['avg_sat']:.4f}, "
              f"Score: {best['score']:.4f}")
        print(f"Utilization: {{ {', '.join(f'{k}: {v:.3f}' for k, v in best['detail']['utilization'].items())} }}")
    return best


def annual_profit(detail, config, prices=None, fixed_cost_mult=1.0,
                  per_service_visits=None):
    """Compute annual profit per station.

    If per_service_visits provided ({site: {svc: annual_visits}}), use exact
    service-level revenue/cost. Otherwise approximate by average margin.
    """
    if prices is None:
        prices = BASE_PRICE
    profits = {}
    for site, scale in config.items():
        if scale is None:
            continue
        s = SCALES[scale]
        fixed_annual = s["daily_fixed"] * fixed_cost_mult * 365
        depreciation = s["build_wan"] * 10000 / DEPRECIATION_YEARS
        if per_service_visits and site in per_service_visits:
            visits = per_service_visits[site]
            revenue = sum(visits[svc] * prices[svc] for svc in SERVICES)
            direct = sum(visits[svc] * DIRECT_COST[svc] for svc in SERVICES)
        else:
            annual_total_visits = detail["effective_daily"][site] * 365
            avg_margin = sum(prices[svc] - DIRECT_COST[svc] for svc in SERVICES) / len(SERVICES)
            revenue = annual_total_visits * (sum(prices[svc] for svc in SERVICES) / len(SERVICES))
            direct = annual_total_visits * (sum(DIRECT_COST[svc] for svc in SERVICES) / len(SERVICES))
        profits[site] = revenue - direct - fixed_annual - depreciation
    return profits


def per_service_annual_visits(detail, config, constrained_demand_df):
    """For each station, the annual visits by service, accounting for satisfaction scaling."""
    out = {}
    for site, scale in config.items():
        if scale is None:
            continue
        served = [c for c, s in detail["assign"].items() if s == site]
        svc_visits = {svc: 0.0 for svc in SERVICES}
        for c in served:
            sat = detail["satisfaction"][c]
            for svc in SERVICES:
                mask = ((constrained_demand_df["community"] == c) &
                        (constrained_demand_df["service"] == svc))
                monthly = constrained_demand_df.loc[mask, "demand_per_month"].sum()
                svc_visits[svc] += monthly * 12 * sat  # effective visits
        out[site] = svc_visits
    return out


def main():
    from src.data.loader import load_community_basics, load_distance_matrix
    from src.q1_prediction.population import project_five_years
    from src.q1_prediction.demand_constrained import constrained_demand_year5

    best = find_optimal(120)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    config = best["config"]
    detail = best["detail"]

    # Per-station per-service annual visits (effective)
    cb = load_community_basics()
    forecast = project_five_years(cb[["self_care", "semi_disabled", "disabled"]])
    cd = constrained_demand_year5(forecast[5], cb["income_per_capita"])
    psv = per_service_annual_visits(detail, config, cd)
    profits = annual_profit(detail, config, per_service_visits=psv)

    # Output table 1: which community is assigned where
    rows = []
    for c in COMMUNITIES:
        rows.append({"community": c,
                     "station_scale": config[c] or "-",
                     "assigned_to": detail["assign"][c] or "-",
                     "satisfaction": round(detail["satisfaction"][c], 4)})
    pd.DataFrame(rows).to_csv(TABLES_DIR / "q2_assignment.csv",
                              index=False, encoding="utf-8-sig")

    # Output table 2: per-station info
    sites = [c for c, sc in config.items() if sc is not None]
    rows2 = []
    for site in sites:
        scale = config[site]
        covered_communities = [c for c, s in detail["assign"].items() if s == site]
        covered_elders = sum(forecast[5].sum(axis=1).loc[c] for c in covered_communities)
        rows2.append({"site": site,
                      "scale": scale,
                      "build_wan": SCALES[scale]["build_wan"],
                      "daily_cap": SCALES[scale]["daily_cap"],
                      "covered_communities": ",".join(covered_communities),
                      "covered_elders": int(round(covered_elders)),
                      "daily_effective_visits": round(detail["effective_daily"][site], 1),
                      "utilization": round(detail["utilization"][site], 4),
                      "annual_profit_yuan": round(profits[site], 0)})
    pd.DataFrame(rows2).to_csv(TABLES_DIR / "q2_stations.csv",
                                index=False, encoding="utf-8-sig")

    # Summary
    summary = {
        "total_cost_wan": best["cost_wan"],
        "n_stations": len(sites),
        "coverage": round(best["coverage"], 4),
        "avg_satisfaction": round(best["avg_sat"], 4),
        "score": round(best["score"], 4),
        "feasible": best["feasible_capacity"],
    }
    pd.DataFrame([summary]).to_csv(TABLES_DIR / "q2_summary.csv",
                                    index=False, encoding="utf-8-sig")
    print("\n=== Per-station results ===")
    print(pd.DataFrame(rows2).to_string(index=False))
    print("\n=== Summary ===")
    print(summary)
    return best, profits, psv


if __name__ == "__main__":
    main()
