"""Q2 MILP 重塑：PuLP + CBC 求解。

变量:
  y[i,k] ∈ {0,1}: 在 i 建 k 规模站点
  x[c,i] ∈ [0,1]: c 被 i 服务的比例

目标 (单目标加权): max (1-λ)·coverage + λ·avg_sat

S2 处理：两阶段。先用容量上界估算各站点 S2，固化为常数；再线性 MILP。
"""
import pulp
import pandas as pd
from src.config import (COMMUNITIES, SCALES, SCALE_NAMES, SERVICE_RADIUS_M,
                        BUDGET_WAN_Q2, SAT_WEIGHTS, SAT_FLOOR, SAT_CEILING,
                        TABLES_DIR)
from src.q2_siting.satisfaction import s1_distance, s2_response


def estimate_s2_per_site(distance_df, daily_demand, scale_guess="medium"):
    """估算每个候选位置在 medium 规模下的使用率，给 MILP 一个 S2 常数。"""
    s2_hat = {}
    for i in COMMUNITIES:
        reachable = [c for c in COMMUNITIES
                     if distance_df.loc[c, i] <= SERVICE_RADIUS_M]
        total_dem = sum(daily_demand.loc[c] for c in reachable)
        cap = SCALES[scale_guess]["daily_cap"]
        util_estimate = min(1.0, total_dem / cap) if cap > 0 else 1.0
        s2_hat[i] = s2_response(util_estimate)
    return s2_hat


def build_milp(distance_df, daily_demand, elder_counts, lam=0.5,
               budget_wan=BUDGET_WAN_Q2, s2_hat=None):
    """构造 MILP；返回 (prob, vars dict)。"""
    if s2_hat is None:
        s2_hat = estimate_s2_per_site(distance_df, daily_demand)

    prob = pulp.LpProblem("Q2_MILP", pulp.LpMaximize)
    y = {(i, k): pulp.LpVariable(f"y_{i}_{k}", cat="Binary")
         for i in COMMUNITIES for k in SCALE_NAMES}
    x = {(c, i): pulp.LpVariable(f"x_{c}_{i}", lowBound=0, upBound=1)
         for c in COMMUNITIES for i in COMMUNITIES
         if distance_df.loc[c, i] <= SERVICE_RADIUS_M}

    # S[c,i] 常数
    S = {(c, i): max(SAT_FLOOR, min(SAT_CEILING,
            SAT_WEIGHTS["distance"] * s1_distance(distance_df.loc[c, i])
            + SAT_WEIGHTS["response"] * s2_hat[i]
            + SAT_WEIGHTS["price"] * 1.0))
         for (c, i) in x}

    N_total = elder_counts.sum()
    coverage_term = pulp.lpSum(x[c, i] * elder_counts.loc[c]
                                for (c, i) in x) / N_total
    sat_term = pulp.lpSum(x[c, i] * S[c, i] * elder_counts.loc[c]
                           for (c, i) in x) / N_total
    prob += (1 - lam) * coverage_term + lam * sat_term

    # 每个小区最多一种规模
    for i in COMMUNITIES:
        prob += pulp.lpSum(y[i, k] for k in SCALE_NAMES) <= 1, f"one_scale_{i}"
    # 预算
    prob += pulp.lpSum(y[i, k] * SCALES[k]["build_wan"]
                       for i in COMMUNITIES for k in SCALE_NAMES) <= budget_wan, "budget"
    # 每小区分配总和 ≤ 1
    for c in COMMUNITIES:
        prob += pulp.lpSum(x[c, i] for i in COMMUNITIES
                            if (c, i) in x) <= 1, f"alloc_{c}"
    # x 只能流向开了站的位置
    for (c, i) in x:
        prob += x[c, i] <= pulp.lpSum(y[i, k] for k in SCALE_NAMES), f"site_open_{c}_{i}"
    # 容量
    for i in COMMUNITIES:
        prob += pulp.lpSum(x[c, i] * daily_demand.loc[c]
                            for c in COMMUNITIES if (c, i) in x) <= \
                pulp.lpSum(y[i, k] * SCALES[k]["daily_cap"]
                            for k in SCALE_NAMES), f"capacity_{i}"

    return prob, {"y": y, "x": x, "S": S, "s2_hat": s2_hat}


def solve_milp(lam=0.5, budget_wan=BUDGET_WAN_Q2, time_limit=60, verbose=False):
    """单点求解。"""
    from src.data.loader import load_community_basics, load_distance_matrix
    from src.q1_prediction.population import project_five_years
    from src.q1_prediction.demand_constrained import constrained_demand_year5
    from src.q2_siting.assignment import daily_demand_per_community
    cb = load_community_basics()
    dm = load_distance_matrix()
    forecast = project_five_years(cb[["self_care", "semi_disabled", "disabled"]])
    cd = constrained_demand_year5(forecast[5], cb["income_per_capita"])
    daily = daily_demand_per_community(cd)
    elder_counts = forecast[5].sum(axis=1)

    prob, vars_ = build_milp(dm, daily, elder_counts, lam=lam, budget_wan=budget_wan)
    status = prob.solve(pulp.PULP_CBC_CMD(msg=int(verbose), timeLimit=time_limit))

    config = {c: None for c in COMMUNITIES}
    for (i, k), v in vars_["y"].items():
        if pulp.value(v) > 0.5:
            config[i] = k
    assign = {c: None for c in COMMUNITIES}
    x_val = {}
    for (c, i), v in vars_["x"].items():
        val = pulp.value(v) or 0
        x_val[(c, i)] = val
        if val > 0.5 and (assign[c] is None or val > x_val.get((c, assign[c]), 0)):
            assign[c] = i

    coverage = sum(x_val[(c, i)] * elder_counts.loc[c]
                    for (c, i) in x_val) / elder_counts.sum()
    served = sum(x_val[(c, i)] * elder_counts.loc[c] for (c, i) in x_val)
    avg_sat = (sum(x_val[(c, i)] * vars_["S"][(c, i)] * elder_counts.loc[c]
                    for (c, i) in x_val) / served) if served > 0 else 0.0
    cost = sum(SCALES[config[i]]["build_wan"] for i in COMMUNITIES
                if config[i] is not None)

    return {"config": config, "assign": assign, "x_val": x_val,
            "coverage": coverage, "avg_sat": avg_sat, "cost_wan": cost,
            "lam": lam, "status": pulp.LpStatus[status]}


def main():
    res = solve_milp(lam=0.5, verbose=True)
    print(f"\n=== MILP baseline (λ=0.5) ===")
    print(f"Config: {res['config']}")
    print(f"Coverage: {res['coverage']:.4f}, Avg Sat: {res['avg_sat']:.4f}")
    print(f"Cost: {res['cost_wan']} 万 ; Status: {res['status']}")

    rows = [{"community": c, "scale": res["config"][c] or "-",
             "assigned_to": res["assign"][c] or "-"}
            for c in COMMUNITIES]
    pd.DataFrame(rows).to_csv(TABLES_DIR / "q2_milp_optimal.csv",
                               index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
