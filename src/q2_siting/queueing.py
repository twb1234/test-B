"""M/M/c 排队论分析 — 评估早晚高峰拥塞风险。

替代日均利用率的简化处理。考虑服务时段集中度：
  - 助餐：早 7-9 / 中 11-13 / 晚 17-19，3 个 2-小时窗
  - 日间照料：9-15 全天（6 小时）
  - 上门护理：上午 8-12 / 下午 14-18（4+4 小时）
  - 康复理疗：上午 8-12（4 小时）
  - 助浴：14-17（3 小时下午集中）
  - 紧急救助：24 小时（10 小时计）

每个站点的工作人员数 c 与规模成正比：
  - 小型 c=4 / 中型 c=8 / 大型 c=12

到达率 λ = 月需求 / 30 / 时段小时数
服务率 μ = 4 人次/小时/人（行业经验）
"""
from __future__ import annotations
from math import factorial
import numpy as np
import pandas as pd


# 各服务的工作时段（小时数；高峰窗合计）
SERVICE_HOURS = {
    "meal":         6,    # 早+中+晚 3×2h
    "day_care":     6,    # 全天 9-15
    "home_nursing": 8,    # 上午+下午 4+4
    "rehab":        4,    # 上午 4h
    "bathing":      3,    # 下午 3h
    "emergency":   10,    # 紧急救助按 10h 算
}

# 每个站点员工数（行业经验：1 员工 / 50 人次日均）
# 小型 1000 人次/日 → 20 员工；中型 2000 → 40；大型 3000 → 60
STAFF_BY_SCALE = {"small": 20, "medium": 40, "large": 60}

# 单员工服务率（人次/小时；不同服务异质，取业务平均 5）
MU_PER_STAFF = 5.0


def erlang_c(c: int, rho: float) -> float:
    """Erlang C 公式：等待概率 C(c, ρ) = P(队长 ≥ c)。

    rho = λ / (c·μ)  必须 < 1 才稳定。
    """
    if rho >= 1.0:
        return 1.0
    a = c * rho  # offered load
    sum_terms = sum((a ** k) / factorial(k) for k in range(c))
    last = (a ** c) / (factorial(c) * (1 - rho))
    return last / (sum_terms + last)


def mm_c_metrics(lambda_rate: float, mu_rate: float, c: int) -> dict:
    """M/M/c 关键指标。

    输入：到达率 λ (人次/h), 单台服务率 μ (人次/h), 并行服务台数 c
    输出：rho (利用率), Cc (等待概率), Lq (平均队长),
          Wq (平均等待时间 h), W (系统平均逗留时间 h)
    """
    if mu_rate <= 0 or c <= 0:
        return {"rho": float("inf"), "Cc": 1.0,
                "Lq": float("inf"), "Wq": float("inf"), "W": float("inf"),
                "stable": False}
    rho = lambda_rate / (c * mu_rate)
    if rho >= 1.0:
        return {"rho": rho, "Cc": 1.0,
                "Lq": float("inf"), "Wq": float("inf"), "W": float("inf"),
                "stable": False}
    Cc = erlang_c(c, rho)
    Lq = Cc * rho / (1 - rho)
    Wq = Lq / lambda_rate
    W = Wq + 1.0 / mu_rate
    return {"rho": rho, "Cc": Cc, "Lq": Lq, "Wq": Wq, "W": W,
            "stable": True}


def site_peak_load(monthly_demand_by_service: dict,
                    scale: str) -> pd.DataFrame:
    """对单个站点：计算每项服务在高峰时段的 M/M/c 指标。

    monthly_demand_by_service: {service: 月需求次数}
    scale: 'small' / 'medium' / 'large'
    """
    c = STAFF_BY_SCALE[scale]
    rows = []
    for svc, monthly in monthly_demand_by_service.items():
        hours = SERVICE_HOURS[svc]
        # 高峰时段平均到达率（月需求 / 30 天 / 小时数）
        lambda_rate = monthly / 30.0 / hours
        m = mm_c_metrics(lambda_rate, MU_PER_STAFF, c)
        rows.append({
            "service":         svc,
            "monthly_demand":  int(monthly),
            "lambda_per_hour": round(lambda_rate, 2),
            "staff_c":         c,
            "rho":             round(m["rho"], 3),
            "wait_prob":       round(m["Cc"], 3),
            "avg_queue_len":   round(m["Lq"], 2),
            "avg_wait_min":    round(m["Wq"] * 60, 1) if m["stable"] else None,
            "stable":          m["stable"],
        })
    return pd.DataFrame(rows)


def analyze_all_sites(stations_df: pd.DataFrame,
                       constrained_demand: pd.DataFrame,
                       assignment: dict) -> pd.DataFrame:
    """对 Q2 最优方案的 3 站点做 M/M/c 分析。

    stations_df: q2_stations.csv 读出
    constrained_demand: q1_3 月需求 DataFrame (community/service/elder_type/demand_per_month)
    assignment: {community: site}
    """
    # 把月需求按站点聚合（按 assignment 分配）
    demand_per_site_svc = {}
    for _, row in constrained_demand.iterrows():
        c = row["community"]
        svc = row["service"]
        d = row["demand_per_month"]
        site = assignment.get(c)
        if site is None:
            continue
        key = (site, svc)
        demand_per_site_svc[key] = demand_per_site_svc.get(key, 0) + d

    all_rows = []
    for _, st in stations_df.iterrows():
        site = st["site"]
        scale = st["scale"]
        per_svc = {svc: demand_per_site_svc.get((site, svc), 0)
                   for svc in SERVICE_HOURS}
        df_site = site_peak_load(per_svc, scale)
        df_site.insert(0, "site", site)
        df_site.insert(1, "scale", scale)
        all_rows.append(df_site)
    return pd.concat(all_rows, ignore_index=True)


def main():
    from pathlib import Path
    from src.data.loader import load_community_basics
    from src.q1_prediction.population import project_five_years
    from src.q1_prediction.demand_constrained import constrained_demand_year5
    from src.config import TABLES_DIR

    # Q2 最优配置
    stations_df = pd.read_csv(TABLES_DIR / "q2_stations.csv",
                              encoding="utf-8-sig")
    assign_df = pd.read_csv(TABLES_DIR / "q2_assignment.csv",
                             encoding="utf-8-sig")
    assignment = dict(zip(assign_df["community"], assign_df["assigned_to"]))

    cb = load_community_basics()
    fc = project_five_years(cb[["self_care", "semi_disabled", "disabled"]])
    demand = constrained_demand_year5(fc[5], cb["income_per_capita"])

    result = analyze_all_sites(stations_df, demand, assignment)
    print("\n=== M/M/c 高峰时段排队分析 ===\n")
    print(result.to_string(index=False))

    # 保存为 CSV
    out = TABLES_DIR / "q2_queue_analysis.csv"
    result.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n✓ saved to {out}")

    # 关键洞察
    print("\n=== 关键洞察 ===")
    unstable = result[result["stable"] == False]
    if len(unstable):
        print(f"⚠ 不稳定（ρ ≥ 1，排队无界增长）:")
        print(unstable[["site", "service", "rho", "monthly_demand"]].to_string(index=False))
    high_wait = result[result["avg_wait_min"].fillna(0) > 30]
    if len(high_wait):
        print(f"\n⚠ 平均等待 > 30 分钟:")
        print(high_wait[["site", "service", "rho", "avg_wait_min"]].to_string(index=False))


if __name__ == "__main__":
    main()
