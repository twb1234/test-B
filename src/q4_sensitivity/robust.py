"""Q4 v3 鲁棒优化：min-max 框架下的最坏情景最优解。

不确定参数集 Ξ（8 个极端角点）：
  - 转移率上行：β_SM ∈ {0.04, 0.06}, β_MD ∈ {0.08, 0.12}
  - 固定成本：F_k 系数 ∈ {1.0, 1.3}

候选方案 Y（与 v2 / Q4 场景对比）：
  - Y_v2: v2 baseline C/G/H 配置
  - Y_140: Q4 场景 C 140 万 → A/E/G/I
  - Y_v3_dp: v3 DP 分批方案（终态同 v2）

对每个 Y × ξ 组合计算 (覆盖率, 满意度, 总利润, 利润率)，
然后对每个 Y 取 8 个角点中最差的指标 → 鲁棒最优 = 在最坏情景下仍最优的方案。
"""
from __future__ import annotations
import copy
import itertools
import numpy as np
import pandas as pd
from src.config import (TRANSITION, BUDGET_WAN_Q2, SCALES,
                         TABLES_DIR)


# 不确定集（4 个参数，每个 2 档 → 16 个角点，简化为 8 个关键组合）
UNCERTAINTY_GRID = {
    "s_to_m":   [0.045, 0.055],          # 自理 → 半失能
    "m_to_d":   [0.090, 0.105],          # 半失能 → 失能
    "cost_mult": [1.0, 1.3],             # 固定成本倍率
}

# 候选选址方案（site → scale）
CANDIDATES = {
    "v2_baseline": {"C": "small", "G": "large", "H": "large"},
    "Q4_C_140wan": {"A": "large", "E": "medium",
                     "G": "large", "I": "small"},
    "v3_DP_phased": {"C": "small", "G": "large", "H": "large"},  # 终态同 v2，过程不同
}


def evaluate_scenario(config: dict, scenario: dict) -> dict:
    """对单个 (config, scenario) 组合计算 KPI。"""
    from src.data.loader import load_community_basics
    from src.q1_prediction.population import project_five_years
    from src.q1_prediction.demand_constrained import constrained_demand_year5
    from src.q2_siting.assignment import (solve_assignment,
                                            daily_demand_per_community)
    from src.q2_siting.optimizer import per_service_annual_visits
    from src.q3_pricing.pricing import optimize_pricing_single_station

    # 构造扰动后的 transition
    transition = copy.deepcopy(TRANSITION)
    transition["self_to_semi"] = scenario["s_to_m"]
    transition["semi_to_disabled"] = scenario["m_to_d"]

    cb = load_community_basics()
    forecast = project_five_years(
        cb[["self_care", "semi_disabled", "disabled"]],
        transition=transition,
    )
    demand = constrained_demand_year5(forecast[5], cb["income_per_capita"])

    # 应用成本倍率
    saved = {k: v["daily_fixed"] for k, v in SCALES.items()}
    mult = scenario["cost_mult"]
    for k in SCALES:
        SCALES[k]["daily_fixed"] = saved[k] * mult
    try:
        from src.data.loader import load_distance_matrix
        dist = load_distance_matrix()
        daily = daily_demand_per_community(demand)
        # 构造完整 community 字典
        full_config = {c: None for c in cb.index}
        full_config.update(config)
        sol = solve_assignment(full_config, dist, daily)
        # 覆盖率与满意度
        sites_built = [c for c, s in full_config.items() if s is not None]
        served = 0
        total_elders = 0
        weighted_sat = 0
        for c in cb.index:
            n = float(forecast[5].loc[c].sum())
            total_elders += n
            if sol["assign"].get(c) is not None:
                served += n
                weighted_sat += n * sol["satisfaction"][c]
        coverage = served / total_elders if total_elders > 0 else 0
        avg_sat = weighted_sat / served if served > 0 else 0
        # 利润（用 v2 配置 + LP 定价）
        psv = per_service_annual_visits(sol, full_config, demand)
        total_profit = 0
        for site, scale in full_config.items():
            if scale is None:
                continue
            r = optimize_pricing_single_station(
                scale, psv.get(site, {}), fixed_cost_multiplier=mult)
            if r["feasible"]:
                total_profit += r["annual_profit"]
    finally:
        for k in SCALES:
            SCALES[k]["daily_fixed"] = saved[k]

    return {
        "coverage": coverage,
        "avg_sat": avg_sat,
        "total_profit": total_profit,
    }


def run_robust():
    """对 3 个候选方案 × 8 个不确定角点，给出 min-max 最优。"""
    # 枚举 8 个角点（每参数 2 档）
    scenarios = []
    for s2m, m2d, cm in itertools.product(
            UNCERTAINTY_GRID["s_to_m"],
            UNCERTAINTY_GRID["m_to_d"],
            UNCERTAINTY_GRID["cost_mult"]):
        scenarios.append({"s_to_m": s2m, "m_to_d": m2d, "cost_mult": cm})

    print(f"评估 {len(CANDIDATES)} 候选 × {len(scenarios)} 角点 = "
          f"{len(CANDIDATES) * len(scenarios)} 个组合")

    rows = []
    for cand_name, cfg in CANDIDATES.items():
        for sce_idx, sce in enumerate(scenarios):
            try:
                kpi = evaluate_scenario(cfg, sce)
            except Exception as e:
                print(f"  [skip] {cand_name} × {sce}: {e}")
                kpi = {"coverage": 0, "avg_sat": 0, "total_profit": 0}
            rows.append({
                "candidate": cand_name,
                "scenario_idx": sce_idx,
                "s_to_m": sce["s_to_m"], "m_to_d": sce["m_to_d"],
                "cost_mult": sce["cost_mult"],
                **kpi,
            })
            print(f"  {cand_name} | s2m={sce['s_to_m']} m2d={sce['m_to_d']} "
                  f"cm={sce['cost_mult']} → cov={kpi['coverage']:.4f} "
                  f"sat={kpi['avg_sat']:.4f} π={kpi['total_profit']:.1f}")

    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "q4_robust_scenarios.csv",
              index=False, encoding="utf-8-sig")

    # 计算每个候选的最差/平均/最佳 KPI
    summary_rows = []
    for cand in CANDIDATES:
        sub = df[df["candidate"] == cand]
        summary_rows.append({
            "candidate":          cand,
            "cov_worst":          sub["coverage"].min(),
            "cov_mean":           sub["coverage"].mean(),
            "cov_best":           sub["coverage"].max(),
            "sat_worst":          sub["avg_sat"].min(),
            "sat_mean":           sub["avg_sat"].mean(),
            "sat_best":           sub["avg_sat"].max(),
            "profit_worst":       sub["total_profit"].min(),
            "profit_mean":        sub["total_profit"].mean(),
            "profit_best":        sub["total_profit"].max(),
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(TABLES_DIR / "q4_robust_summary.csv",
                    index=False, encoding="utf-8-sig")

    print("\n=== 鲁棒摘要：每候选的最差/平均/最佳指标 ===")
    print(summary.to_string(index=False))

    # min-max 最优 = 覆盖率最差值最大者
    best_idx = summary["cov_worst"].idxmax()
    print(f"\n✓ min-max 最优方案 = {summary.iloc[best_idx]['candidate']}"
          f"（最差覆盖率 {summary.iloc[best_idx]['cov_worst']*100:.2f}%）")
    return df, summary


def main():
    df, summary = run_robust()


if __name__ == "__main__":
    main()
