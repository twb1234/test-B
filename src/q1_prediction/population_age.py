"""Q1.1 v3 升级：年龄分层 Markov 递推模型（9 状态）。

状态空间：(健康, 年龄) ∈ {S, M, D} × {60-69, 70-79, 80+} = 9 维。

转移机制（每年）：
1) 健康向下转移：S→M, M→D，概率随年龄递增
2) 年龄向上迁移：每年 10% 从 60-69 → 70-79，10% 从 70-79 → 80+
   （即每年龄段平均 10 年停留时间）
3) 死亡：分年龄分层，60-69: 1.5%, 70-79: 5%, 80+: 12%
4) 新增：年新增老人 = 7% × 总老人，全部进入 (S, 60-69)

参数来源（专家共识 + GB/T 26395-2010 中国 60+ 人口结构）：
  初始年龄分布：60-69: 55%, 70-79: 30%, 80+: 15%
  健康转移率（v2 全年龄统一 4.5%/10% 已是平均；按年龄分层后）：
    60-69:  S→M 3.0%, M→D 8.0%
    70-79:  S→M 5.0%, M→D 12.0%
    80+:    S→M 7.0%, M→D 16.0%
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import COMMUNITIES, TABLES_DIR


AGE_GROUPS = ["60-69", "70-79", "80+"]
HEALTH_STATES = ["S", "M", "D"]   # self_care / semi_disabled / disabled

# 各年龄层 (S→M, M→D) 转移率
TRANSITION_BY_AGE = {
    "60-69": {"s_to_m": 0.030, "m_to_d": 0.080, "death": 0.015},
    "70-79": {"s_to_m": 0.050, "m_to_d": 0.120, "death": 0.050},
    "80+":   {"s_to_m": 0.070, "m_to_d": 0.160, "death": 0.120},
}

# 年龄迁移率（每年 10% 进入下一层，对应 10 年平均停留）
AGE_PROGRESSION = 0.10

# 新增 60+ 老人比例（来自 v2 配置 TRANSITION["new_entrant_rate"]）
NEW_ENTRANT_RATE = 0.07

# 初始年龄分布（GB/T 26395-2010）
INIT_AGE_DIST = {"60-69": 0.55, "70-79": 0.30, "80+": 0.15}


def init_state_matrix(initial_3state: pd.DataFrame) -> dict:
    """把 v2 的 (community, [S, M, D]) 拆分为 (community, age, health) 9 元矩阵。

    输入：DataFrame indexed by community，columns=['self_care', 'semi_disabled', 'disabled']
    输出：{community: np.array shape (3, 3) — rows=age, cols=health}
    """
    out = {}
    for c in initial_3state.index:
        S, M, D = initial_3state.loc[c, ["self_care", "semi_disabled",
                                          "disabled"]].astype(float).values
        mat = np.zeros((3, 3))
        for a_idx, age in enumerate(AGE_GROUPS):
            r = INIT_AGE_DIST[age]
            mat[a_idx, 0] = S * r
            mat[a_idx, 1] = M * r
            mat[a_idx, 2] = D * r
        out[c] = mat
    return out


def project_one_year(mat: np.ndarray) -> np.ndarray:
    """单年递推：输入 shape (3, 3) (age × health)，返回同形状新矩阵。

    顺序：
    1) 健康层内部转移（每个年龄段独立）
    2) 死亡（按年龄）
    3) 年龄迁移（同一健康状态向更老层迁移）
    4) 新增 60+ 人口（按健康自理进入 60-69）
    """
    new_mat = np.zeros_like(mat)
    total_old = mat.sum()

    # === 1) 健康转移 + 2) 死亡 ===
    after_health = np.zeros_like(mat)
    for a_idx, age in enumerate(AGE_GROUPS):
        params = TRANSITION_BY_AGE[age]
        s, m, d = mat[a_idx]
        death = params["death"]
        s2m = params["s_to_m"]
        m2d = params["m_to_d"]
        new_s = s * (1 - death - s2m)
        new_m = m * (1 - death - m2d) + s * s2m
        new_d = d * (1 - death) + m * m2d
        after_health[a_idx] = [new_s, new_m, new_d]

    # === 3) 年龄迁移 ===
    # 从 60-69 → 70-79：迁出 AGE_PROGRESSION 部分
    # 从 70-79 → 80+：同理
    flow_69_to_79 = after_health[0] * AGE_PROGRESSION
    flow_79_to_80 = after_health[1] * AGE_PROGRESSION
    new_mat[0] = after_health[0] - flow_69_to_79
    new_mat[1] = after_health[1] + flow_69_to_79 - flow_79_to_80
    new_mat[2] = after_health[2] + flow_79_to_80

    # === 4) 新增 60+ 进入 (S, 60-69) ===
    new_mat[0, 0] += total_old * NEW_ENTRANT_RATE

    return new_mat


def project_five_years_age(initial_3state: pd.DataFrame,
                            years: int = 5) -> dict:
    """5 年预测（年龄分层）。返回 {year: {community: 3x3 matrix}}。"""
    state = init_state_matrix(initial_3state)
    results = {0: {c: state[c].copy() for c in state}}
    for y in range(1, years + 1):
        new_state = {}
        for c in state:
            new_state[c] = project_one_year(state[c])
        results[y] = new_state
        state = new_state
    return results


def aggregate_to_3state(age_forecast: dict) -> dict:
    """把 9 维 forecast 聚合回 3 状态（按健康加总年龄），便于与 v2 接口兼容。"""
    out = {}
    for y, comm_dict in age_forecast.items():
        rows = []
        for c, mat in comm_dict.items():
            agg = mat.sum(axis=0)  # 沿年龄轴 sum
            rows.append({"community": c,
                         "self_care": agg[0],
                         "semi_disabled": agg[1],
                         "disabled": agg[2]})
        out[y] = pd.DataFrame(rows).set_index("community")
    return out


def to_long_dataframe(age_forecast: dict) -> pd.DataFrame:
    """把 4D 结果展平：(year, community, age, health) 四维长表。"""
    rows = []
    for y, comm_dict in age_forecast.items():
        for c, mat in comm_dict.items():
            for a_idx, age in enumerate(AGE_GROUPS):
                for h_idx, health in enumerate(HEALTH_STATES):
                    rows.append({"year": y, "community": c,
                                 "age": age, "health": health,
                                 "count": float(mat[a_idx, h_idx])})
    return pd.DataFrame(rows)


def main():
    from src.data.loader import load_community_basics
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    cb = load_community_basics()
    init = cb[["self_care", "semi_disabled", "disabled"]]
    forecast = project_five_years_age(init)

    df_long = to_long_dataframe(forecast)
    df_long["count_int"] = df_long["count"].round().astype(int)
    out = TABLES_DIR / "q1_1_population_forecast_age.csv"
    df_long.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"✓ 4D 长表保存到 {out}")

    # 对比聚合后的 3-state 与 v2
    agg = aggregate_to_3state(forecast)
    print("\n=== Y5 各小区聚合（年龄→3 状态）===")
    print(agg[5].round().astype(int))

    # 计算总量
    total_y0 = sum(forecast[0][c].sum() for c in COMMUNITIES)
    total_y5 = sum(forecast[5][c].sum() for c in COMMUNITIES)
    print(f"\nY0 总老人：{total_y0:.0f}")
    print(f"Y5 总老人：{total_y5:.0f}")
    print(f"5 年增长：{(total_y5/total_y0 - 1)*100:.2f}%")

    # 年龄结构演化
    print("\n=== Y5 年龄结构 ===")
    for age in AGE_GROUPS:
        total_age = sum(
            forecast[5][c][AGE_GROUPS.index(age), :].sum() for c in COMMUNITIES
        )
        print(f"  {age}: {total_age:.0f} 人 ({total_age/total_y5*100:.1f}%)")

    # 失能率演化
    print("\n=== Y0 vs Y5 失能率（按健康聚合）===")
    for y in [0, 5]:
        total_D = sum(forecast[y][c][:, 2].sum() for c in COMMUNITIES)
        total = sum(forecast[y][c].sum() for c in COMMUNITIES)
        print(f"  Y{y}: 失能 {total_D:.0f} / 总 {total:.0f} = "
              f"{total_D/total*100:.2f}%")


if __name__ == "__main__":
    main()
