"""Logit 离散选择模型替代 argmax 指派。

行为现实：老人并不"必然"选满意度最高的站点，而是按
    P(c → i) = exp(β · s_{c,i}) / Σ_i' exp(β · s_{c,i'})
分散选择。β 越大越接近 argmax。

β 取值（敏感度分析）：
    β → ∞     退化为 argmax（v2 基准）
    β = 10    高敏感（接近最优但有少量分流）
    β = 2     低敏感（约 10-20% 分流到次优站点）
    β = 0     完全随机均分（无意义）
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import (COMMUNITIES, SCALES, SERVICE_RADIUS_M,
                         BASE_PRICE, SERVICES)
from src.q2_siting.satisfaction import (s1_distance, s2_response,
                                          s3_price, total_satisfaction)


def _avg_s3_at_baseline(prices: dict) -> float:
    vals = [s3_price(prices[svc], BASE_PRICE[svc]) for svc in SERVICES]
    return sum(vals) / len(vals)


def _softmax(scores: np.ndarray, beta: float) -> np.ndarray:
    """带温度 β 的 softmax。"""
    if np.isinf(beta):
        # argmax 退化
        out = np.zeros_like(scores)
        if scores.max() <= 0:
            return out
        out[np.argmax(scores)] = 1.0
        return out
    x = beta * scores
    x = x - x.max()  # 数值稳定
    e = np.exp(x)
    return e / e.sum()


def solve_assignment_logit(config: dict,
                            distance_df: pd.DataFrame,
                            daily_demand: pd.Series,
                            prices: dict | None = None,
                            beta: float = 10.0,
                            max_iters: int = 30,
                            tol: float = 0.005) -> dict:
    """Logit 版指派 + 不动点迭代（处理 S2 依赖利用率的耦合）。

    返回与 solve_assignment 相同结构 + 多 `choice_prob` 矩阵：
        choice_prob: pd.DataFrame  rows=COMMUNITIES, cols=sites
                     第 (c, i) 元素 = 小区 c 选择站点 i 的概率
    """
    if prices is None:
        prices = BASE_PRICE
    sites = [c for c, s in config.items() if s is not None]
    if not sites:
        return {"assign": {c: None for c in COMMUNITIES},
                "utilization": {}, "satisfaction": {c: 0.0 for c in COMMUNITIES},
                "effective_daily": {}, "converged": True,
                "choice_prob": pd.DataFrame()}

    util = {s: 0.0 for s in sites}
    s3_avg = _avg_s3_at_baseline(prices)

    converged = False
    choice_prob = pd.DataFrame(0.0, index=COMMUNITIES, columns=sites)
    sat = {c: 0.0 for c in COMMUNITIES}
    new_eff = {s: 0.0 for s in sites}

    for _ in range(max_iters):
        # 重置每轮
        choice_prob = pd.DataFrame(0.0, index=COMMUNITIES, columns=sites)
        sat = {c: 0.0 for c in COMMUNITIES}

        for c in COMMUNITIES:
            # 计算每个可达站点的满意度
            scores = np.full(len(sites), -1.0)
            for k, s in enumerate(sites):
                d = distance_df.loc[c, s]
                if d > SERVICE_RADIUS_M:
                    continue
                s1 = s1_distance(d)
                s2 = s2_response(util[s])
                scores[k] = total_satisfaction(s1, s2, s3_avg)
            # 过滤不可达（保留正分）
            mask = scores > 0
            if not mask.any():
                continue
            valid_scores = scores.copy()
            valid_scores[~mask] = -np.inf  # softmax 中 e^-∞ = 0
            probs = _softmax(valid_scores, beta)
            for k, s in enumerate(sites):
                if probs[k] > 0:
                    choice_prob.loc[c, s] = probs[k]
            # 加权平均满意度（在所有选项上）
            sat[c] = float(np.sum(probs[mask] * scores[mask]))

        # 实际有效服务 = 每小区按概率分散到各站点 × 满意度
        new_eff = {s: 0.0 for s in sites}
        for c in COMMUNITIES:
            for s in sites:
                p = float(choice_prob.loc[c, s])
                if p > 0:
                    # 期望日服务 = 概率 × 日需求 × 该小区满意度
                    new_eff[s] += p * daily_demand.loc[c] * sat[c]

        new_util = {s: new_eff[s] / SCALES[config[s]]["daily_cap"]
                    for s in sites}
        diff = max(abs(new_util[s] - util[s]) for s in sites)
        util = new_util
        if diff < tol:
            converged = True
            break

    # 兼容旧接口：assign 给出每小区的最可能站点（argmax of choice_prob）
    assign = {}
    for c in COMMUNITIES:
        row = choice_prob.loc[c]
        if row.sum() > 0:
            assign[c] = row.idxmax()
        else:
            assign[c] = None

    return {"assign": assign,
            "utilization": util,
            "satisfaction": sat,
            "effective_daily": new_eff,
            "converged": converged,
            "choice_prob": choice_prob,
            "beta": beta}


def main():
    from src.data.loader import load_distance_matrix, load_community_basics
    from src.q1_prediction.population import project_five_years
    from src.q1_prediction.demand_constrained import constrained_demand_year5
    from src.q2_siting.assignment import daily_demand_per_community

    dist = load_distance_matrix()
    cb = load_community_basics()
    fc = project_five_years(cb[["self_care", "semi_disabled", "disabled"]])
    demand = constrained_demand_year5(fc[5], cb["income_per_capita"])
    daily = daily_demand_per_community(demand)

    # 用 Q2 最优配置 C/G/H
    config = {c: None for c in COMMUNITIES}
    config["C"] = "small"
    config["G"] = "large"
    config["H"] = "large"

    print("=== β → ∞ (argmax 等价) ===")
    r = solve_assignment_logit(config, dist, daily, beta=np.inf)
    print(f"覆盖小区数: {sum(1 for v in r['assign'].values() if v)}")
    print(f"利用率: {r['utilization']}")
    print(f"平均满意度: {sum(r['satisfaction'].values())/len(r['satisfaction']):.4f}")
    print()
    print("=== β = 10 (高敏感) ===")
    r = solve_assignment_logit(config, dist, daily, beta=10.0)
    print(f"利用率: {r['utilization']}")
    print(f"平均满意度: {sum(r['satisfaction'].values())/len(r['satisfaction']):.4f}")
    print("\n选择概率矩阵 (10 × 3)：")
    print(r["choice_prob"].round(3))
    print()
    print("=== β = 2 (低敏感) ===")
    r = solve_assignment_logit(config, dist, daily, beta=2.0)
    print(f"利用率: {r['utilization']}")
    print(f"平均满意度: {sum(r['satisfaction'].values())/len(r['satisfaction']):.4f}")
    print("\n选择概率矩阵 (10 × 3)：")
    print(r["choice_prob"].round(3))


if __name__ == "__main__":
    main()
