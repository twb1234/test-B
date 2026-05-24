"""多阶段动态规划：5 年滚动扩建路径。

替代 v2 的"一次性建设" — 允许逐年开建/升级，节省早期资金占用。

决策模型（简化）：
- 候选站点：Q2 最优配置中的 3 个位置 {C, G, H}
- 每个站点状态机：未建 → 小 → 中 → 大（不可降级）
- 决策变量：每个站点 i 的"建设/升级时间表" — 5 年内可执行至多 3 次升级动作
- 状态空间约 4^3 × 5 时间 = ~320 个可行轨迹（小规模，可枚举）

目标：5 年累计净现值 NPV 最大
    NPV = Σ_t [(年收入_t - 年建设成本_t) / (1+r)^t]，r = 0.05 折现率

年收入计算：
- 假定每个已建站点按当年需求服务，年利润 ≈ Q2/Q3 的对应站规模利润
- 简化：用 Q2 求出的稳态年利润，未建年份计为 0

约束：
- 累计建设成本 ≤ 120 万（与 v2 一致）
- 最终 Y5 配置等于 v2 最优 (C 小, G 大, H 大)
"""
from __future__ import annotations
from itertools import product
import numpy as np
import pandas as pd

# Q2 最优站点 (站点位置 → 最终规模)
FINAL_CONFIG = {"C": "small", "G": "large", "H": "large"}

# 各规模的建设成本（万元）
BUILD_COST = {"small": 18, "medium": 32, "large": 45}

# 升级成本（差额）
UPGRADE_COST = {
    ("small", "medium"): 32 - 18,
    ("small", "large"):  45 - 18,
    ("medium", "large"): 45 - 32,
}

# 各规模 Y5 满负荷年净利润（万元/年；来自 Q3 station_summary）
ANNUAL_PROFIT_FULL = {"small": 37.8, "medium": 100.0, "large": 163.0}

# 早期需求渐增（人口逐年增长 +10.4%），按 Y5 总需求的比例
# 同时 Y0-Y4 阶段还在容量爬坡期（用户认知 + 服务习惯）
DEMAND_RAMP = {0: 0.55, 1: 0.70, 2: 0.82, 3: 0.91, 4: 0.96, 5: 1.00}

# 年度建设预算上限（迫使分批建设；现实中政府投资有年度配额）
ANNUAL_BUDGET_CAP = 60.0  # 万元/年

# 折现率（市政公益项目按 8%；高于商业项目但低于风险投资）
DISCOUNT_RATE = 0.08

# 时段
YEARS = 5


def annual_profit(scale: str, year: int) -> float:
    """考虑早期需求不饱和的年利润。"""
    return ANNUAL_PROFIT_FULL[scale] * DEMAND_RAMP.get(year, 1.0)

# 规模顺序
SIZE_ORDER = ["none", "small", "medium", "large"]


def _is_valid_path(path: list) -> bool:
    """检查单个站点的 5 年规模路径是否单调不降。"""
    for t in range(YEARS):
        if SIZE_ORDER.index(path[t]) < SIZE_ORDER.index(path[t-1] if t > 0 else "none"):
            return False
    return True


def _path_npv(path_dict: dict) -> dict:
    """计算单个完整方案的 NPV 与年度现金流（含早期需求不饱和）。

    path_dict: {site: [size_y0, size_y1, ..., size_y4]}，size 是 "none"/"small"/"medium"/"large"
    """
    yearly_build = [0.0] * YEARS
    yearly_revenue = [0.0] * YEARS

    for site, sizes in path_dict.items():
        prev = "none"
        for t in range(YEARS):
            cur = sizes[t]
            if cur != prev:
                if prev == "none":
                    cost = BUILD_COST[cur]
                else:
                    cost = UPGRADE_COST.get((prev, cur),
                                             BUILD_COST[cur] - BUILD_COST[prev])
                yearly_build[t] += cost
            if cur != "none":
                yearly_revenue[t] += annual_profit(cur, t)
            prev = cur

    # 年度预算约束：任一年建设超过 ANNUAL_BUDGET_CAP 视为不可行
    feasible = all(b <= ANNUAL_BUDGET_CAP + 1e-6 for b in yearly_build)

    npv = 0.0
    for t in range(YEARS):
        cf = yearly_revenue[t] - yearly_build[t]
        npv += cf / (1 + DISCOUNT_RATE) ** t

    total_build = sum(yearly_build)
    total_revenue = sum(yearly_revenue)
    return {
        "npv": npv,
        "total_build_wan": total_build,
        "total_revenue_wan": total_revenue,
        "yearly_build": yearly_build,
        "yearly_revenue": yearly_revenue,
        "feasible": feasible,
    }


def _enumerate_paths_for_site(target_size: str) -> list:
    """枚举单个站点的所有合法 5 年路径（首次开建年 t0 ∈ {0..4}，
    若有中间规模可升级，最终达到 target_size）。

    简化：只考虑"直接到目标规模"和"小→中→大渐进"。
    """
    paths = []
    # 直接到 target 的开建时机
    for t0 in range(YEARS):
        path = ["none"] * t0 + [target_size] * (YEARS - t0)
        paths.append(tuple(path))

    # 渐进升级（仅 target=large 时有意义）
    if target_size == "large":
        for t_s in range(YEARS):
            for t_m in range(t_s + 1, YEARS):
                for t_l in range(t_m + 1, YEARS):
                    path = (["none"] * t_s
                            + ["small"] * (t_m - t_s)
                            + ["medium"] * (t_l - t_m)
                            + ["large"] * (YEARS - t_l))
                    paths.append(tuple(path))
                # 小→大跳跃
                path = (["none"] * t_s
                        + ["small"] * (t_l - t_s)
                        + ["large"] * (YEARS - t_l))
                paths.append(tuple(path))

    return list(set(paths))  # 去重


def find_optimal_dp(budget_wan: float = 120.0) -> dict:
    """枚举所有合法的完整方案，找 NPV 最大且总建设 ≤ 预算的方案。"""
    site_paths = {
        site: _enumerate_paths_for_site(final_size)
        for site, final_size in FINAL_CONFIG.items()
    }

    best = None
    best_npv = -np.inf
    total_evaluated = 0

    sites = list(site_paths.keys())
    paths_list = [site_paths[s] for s in sites]

    for combo in product(*paths_list):
        path_dict = {sites[k]: list(combo[k]) for k in range(len(sites))}
        res = _path_npv(path_dict)
        total_evaluated += 1
        if res["total_build_wan"] > budget_wan:
            continue
        if not res["feasible"]:
            continue
        if res["npv"] > best_npv:
            best_npv = res["npv"]
            best = {"path_dict": path_dict, **res}

    return best, total_evaluated


def baseline_v2_npv() -> dict:
    """v2 一次性建设方案的 NPV 作为对比基准。"""
    path_dict = {
        "C": ["small"] * YEARS,
        "G": ["large"] * YEARS,
        "H": ["large"] * YEARS,
    }
    return _path_npv(path_dict), path_dict


def main():
    print("=" * 60)
    print("Q2 v3 多阶段动态规划：5 年滚动扩建")
    print("=" * 60)

    # v2 基准
    v2_npv, v2_path = baseline_v2_npv()
    print(f"\n[v2 一次性建设基准]")
    print(f"  路径: C 小→小→小→小→小, G 大×5, H 大×5")
    print(f"  Y0 全部建好，建设 {v2_npv['total_build_wan']:.0f} 万")
    print(f"  5 年累计收入 {v2_npv['total_revenue_wan']:.1f} 万")
    print(f"  NPV (r={DISCOUNT_RATE}) = {v2_npv['npv']:.2f} 万")
    print(f"  年度现金流: {[f'{v:+.1f}' for v in [v2_npv['yearly_revenue'][t]-v2_npv['yearly_build'][t] for t in range(YEARS)]]}")

    # v3 DP
    print(f"\n[v3 动态规划搜索]")
    best, n_eval = find_optimal_dp(budget_wan=120)
    print(f"  评估方案数: {n_eval}")
    print(f"\n[v3 最优路径]")
    for site in ["C", "G", "H"]:
        print(f"  {site}: {' → '.join(best['path_dict'][site])}")
    print(f"  建设总 {best['total_build_wan']:.0f} 万")
    print(f"  5 年累计收入 {best['total_revenue_wan']:.1f} 万")
    print(f"  NPV (r={DISCOUNT_RATE}) = {best['npv']:.2f} 万")
    print(f"  年度建设: {[f'{v:.0f}' for v in best['yearly_build']]}")
    print(f"  年度收入: {[f'{v:.1f}' for v in best['yearly_revenue']]}")

    # 改善幅度
    delta = best["npv"] - v2_npv["npv"]
    pct = delta / abs(v2_npv["npv"]) * 100 if v2_npv["npv"] != 0 else 0
    print(f"\n[改善]")
    print(f"  NPV 提升: {delta:+.2f} 万 ({pct:+.2f}%)")
    v2_y0_build = sum(BUILD_COST[v2_path[site][0]]
                       for site in v2_path if v2_path[site][0] != "none")
    print(f"  Y0 建设资金: v2={v2_y0_build:.0f} 万 → v3={best['yearly_build'][0]:.0f} 万")

    # 保存
    from src.config import TABLES_DIR
    rows = []
    for site in ["C", "G", "H"]:
        for t in range(YEARS):
            rows.append({"site": site, "year": t,
                         "size": best["path_dict"][site][t]})
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "q2_dp_optimal_path.csv",
              index=False, encoding="utf-8-sig")
    # 现金流表
    cash_rows = []
    for t in range(YEARS):
        cash_rows.append({
            "year": t,
            "v2_build": v2_npv["yearly_build"][t],
            "v2_revenue": v2_npv["yearly_revenue"][t],
            "v2_cashflow": v2_npv["yearly_revenue"][t] - v2_npv["yearly_build"][t],
            "v3_build": best["yearly_build"][t],
            "v3_revenue": best["yearly_revenue"][t],
            "v3_cashflow": best["yearly_revenue"][t] - best["yearly_build"][t],
        })
    cash_df = pd.DataFrame(cash_rows)
    cash_df.to_csv(TABLES_DIR / "q2_dp_cashflow.csv",
                    index=False, encoding="utf-8-sig")
    print(f"\n✓ 保存至 q2_dp_optimal_path.csv 与 q2_dp_cashflow.csv")
    return best


if __name__ == "__main__":
    main()
