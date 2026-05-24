"""Given a configuration, assign each community to its best station and
iterate until utilization-dependent satisfaction converges (fixed point).
"""
import pandas as pd
from src.config import COMMUNITIES, SCALES, SERVICE_RADIUS_M, BASE_PRICE, SERVICES
from src.q2_siting.satisfaction import s1_distance, s2_response, s3_price, total_satisfaction


def daily_demand_per_community(constrained_demand_df: pd.DataFrame) -> pd.Series:
    """Monthly total demand (all services × all elder types) -> daily (÷30) per community."""
    monthly_total = constrained_demand_df.groupby("community")["demand_per_month"].sum()
    return monthly_total / 30.0


def _avg_s3_at_baseline(prices: dict) -> float:
    """Average S3 across services (excluding emergency where base=0 anyway)."""
    vals = [s3_price(prices[svc], BASE_PRICE[svc]) for svc in SERVICES]
    return sum(vals) / len(vals)


def solve_assignment(config: dict, distance_df: pd.DataFrame,
                     daily_demand: pd.Series,
                     prices: dict = None,
                     max_iters: int = 30, tol: float = 0.005) -> dict:
    """
    config: {community: scale_name or None}
    prices: per-service prices (defaults to BASE_PRICE -> S3 = 1.0)

    Returns dict with:
      assign: {community: chosen_site or None}
      utilization: {site: rate ∈ [0, +∞)}
      satisfaction: {community: float ∈ [0, 1]}
      effective_daily: {site: served person-visits/day}
      converged: bool
    """
    if prices is None:
        prices = BASE_PRICE
    sites = [c for c, s in config.items() if s is not None]
    if not sites:
        return {"assign": {c: None for c in COMMUNITIES},
                "utilization": {}, "satisfaction": {c: 0.0 for c in COMMUNITIES},
                "effective_daily": {}, "converged": True}

    util = {s: 0.0 for s in sites}
    s3_avg = _avg_s3_at_baseline(prices)

    converged = False
    for _ in range(max_iters):
        assign, sat = {}, {}
        for c in COMMUNITIES:
            best_sat, best_site = -1.0, None
            for s in sites:
                d = distance_df.loc[c, s]
                if d > SERVICE_RADIUS_M:
                    continue
                s1 = s1_distance(d)
                s2 = s2_response(util[s])
                tot = total_satisfaction(s1, s2, s3_avg)
                if tot > best_sat:
                    best_sat, best_site = tot, s
            assign[c] = best_site
            sat[c] = best_sat if best_site is not None else 0.0

        # Effective daily visits = theoretical × satisfaction
        new_eff = {s: 0.0 for s in sites}
        for c in COMMUNITIES:
            s = assign[c]
            if s is None:
                continue
            new_eff[s] += daily_demand.loc[c] * sat[c]

        new_util = {s: new_eff[s] / SCALES[config[s]]["daily_cap"] for s in sites}
        diff = max(abs(new_util[s] - util[s]) for s in sites)
        util = new_util
        if diff < tol:
            converged = True
            break

    return {"assign": assign, "utilization": util, "satisfaction": sat,
            "effective_daily": new_eff, "converged": converged}
