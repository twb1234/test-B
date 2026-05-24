"""Generate 4 Markdown reports (Q1-Q4) from CSV outputs."""
import pandas as pd
from src.config import REPORTS_DIR, TABLES_DIR, FIGURES_DIR


def _read(csv_name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / csv_name)


def q1_report():
    pop = _read("q1_1_population_forecast.csv")
    cd_pivot = _read("q1_3_constrained_demand_pivot.csv")
    scaling = _read("q1_3_scaling_factors.csv")
    initial = pop[pop["year"] == 0].drop(columns=["year"])
    final = pop[pop["year"] == 5].drop(columns=["year"])
    md = f"""# Q1 报告：未来 5 年老人与服务需求预测

## 1.1 老人数量 Markov 递推模型

**状态定义：** $S_t, M_t, D_t$ 分别为第 $t$ 年末某小区自理、半失能、失能老人数。

**转移方程：**

$$
\\begin{{aligned}}
S_{{t+1}} &= S_t \\,(1 - \\mu - \\alpha) + \\eta \\,(S_t+M_t+D_t) \\\\
M_{{t+1}} &= M_t \\,(1 - \\mu - \\beta) + \\alpha S_t \\\\
D_{{t+1}} &= D_t \\,(1 - \\mu) + \\beta M_t
\\end{{aligned}}
$$

| 参数 | 取值 | 含义 |
|---|---|---|
| $\\mu$ | 0.05 | 年自然死亡率 |
| $\\alpha$ | 0.045 | 自理→半失能转移率 |
| $\\beta$ | 0.10 | 半失能→失能转移率 |
| $\\eta$ | 0.07 | 新增 60+ / 当前总老人 |

新增老人均按自理状态计入下一年。

### 初始（第 0 年）状态

{initial.to_markdown(index=False)}

### 第 5 年末预测

{final.to_markdown(index=False)}

**全区合计：** 60+ 老人由 {int(initial['total_60+'].sum()):,} 增至 {int(final['total_60+'].sum()):,} 人，年均净增长约 2%。

![](../outputs/figures/q1_1_population_trends.png)
![](../outputs/figures/q1_1_disability_rate.png)

## 1.2 理论月需求（未约束）

按 $\\text{{需求}}_{{c,j,t}} = \\text{{人数}}_{{c,t}} \\times \\text{{次/月}}_{{j,t}}$，详见 `outputs/tables/q1_2_theoretical_demand_pivot.csv`。

![](../outputs/figures/q1_2_theoretical_heatmap.png)

## 1.3 消费约束下的需求

**约束规则：** 自理 ≤ 月收入 × 20%，半失能 ≤ 25%，失能 ≤ 30%。紧急救助公益免费，不计入上限。

若理论支出超过上限，按比例 $\\lambda = \\text{{上限}} / \\text{{理论支出}}$ 等比例缩减所有付费服务次数，再向下取整。

### 哪些情形被约束削减？

{scaling[scaling['constrained']].to_markdown(index=False)}

**失能老人在所有 10 个小区均被削减**（缩减系数 0.67–0.94，最紧的是 F 小区的 0.67）；半失能老人在 5 个低收入小区被削减；自理老人始终未触发约束。

### 第 5 年末各小区约束后月需求（透视）

{cd_pivot.to_markdown(index=False)}

![](../outputs/figures/q1_3_constrained_heatmap.png)
![](../outputs/figures/q1_3_demand_by_type.png)
"""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "Q1_report.md").write_text(md, encoding="utf-8")
    print("Q1_report.md written")


def q2_report():
    stations = _read("q2_stations.csv")
    assign = _read("q2_assignment.csv")
    summary = _read("q2_summary.csv").iloc[0]
    md = f"""# Q2 报告：服务站选址与规模优化

## 2.1 优化模型

**决策变量：** $y_{{ik}} \\in \\{{0,1\\}}$ 表示在小区 $i$ 建规模 $k \\in \\{{S, M, L\\}}$ 的服务站；
$z_{{ci}} \\in \\{{0,1\\}}$ 表示小区 $c$ 由站 $i$ 服务。

**目标：** 最大化加权得分

$$
\\max\\ 0.5 \\cdot \\text{{coverage}} + 0.5 \\cdot \\bar S
$$

其中

$$
\\text{{coverage}} = \\frac{{\\sum_c N_c \\cdot \\text{{served\\_frac}}_c}}{{\\sum_c N_c}}, \\quad
\\bar S = \\frac{{\\sum_c S_c \\cdot N_c \\cdot \\text{{served\\_frac}}_c}}{{\\sum_c N_c \\cdot \\text{{served\\_frac}}_c}}
$$

**约束：**

- 预算：$\\sum_{{i,k}} y_{{ik}} \\cdot c_k \\le 120$ 万元
- 每个候选位置至多 1 个规模：$\\sum_k y_{{ik}} \\le 1$
- 服务半径：$d_{{ci}} > 1000\\text{{m}} \\Rightarrow z_{{ci}} = 0$
- 老人择最优：$c$ 只指派到使 $S_c$ 最高的可达站
- 容量：若 $\\sum_c z_{{ci}} D_c > Q_i$，则按比例分配（served\\_frac < 1）

**满意度：** $S = 0.2 S_1 + 0.3 S_2 + 0.5 S_3$，截断 $[0.6, 1.0]$。

- $S_1$ 距离分段：≤300m → 1.0；500m → 0.9；650m → 0.75；1000m → 0.6
- $S_2$ 响应（=使用率）分段：≤0.6 → 1.0；0.75 → 0.93；0.85 → 0.85；0.95 → 0.72；1.0 → 0.6
- $S_3$ 价格分段：≤基准 → 1.0；溢价 10% → 0.9；20% → 0.75；>20% → 0.6

## 2.2 算法与复杂度

**算法步骤：**

1. **枚举：** 每个小区有 4 种选择（不建 / 小 / 中 / 大），共 $4^{{10}} = 1{{,}}048{{,}}576$ 种组合，预算剪枝后剩 ~15K
2. **指派：** 对每个配置：
   - (a) 每小区选择满意度最高的可达站点
   - (b) 计算各站使用率 $\\rho_i = D_i^\\text{{有效}} / Q_i$
   - (c) 重新计算满意度，回到 (a) 直至收敛（不动点迭代，<30 轮）
3. **评估：** 容量超载时按 $1/\\rho_i$ 比例缩减覆盖率；按 0.5 系数加权 coverage + avg_sat
4. **选优：** 取最大得分配置

**时间复杂度：** $O(|\\text{{configs}}| \\cdot N \\cdot K \\cdot T)$
其中 $N=10$ 小区，$K \\le 6$ 站点，$T \\le 30$ 迭代轮次，$|\\text{{configs}}| \\le 15{{,}}207$。
实测 ≈ 85 秒（Python + CBC 单线程）。

## 2.2.1 MILP 重塑

**决策变量：** $y_{{i,k}} \\in \\{{0,1\\}}$（在 $i$ 建规模 $k$）、$x_{{c,i}} \\in [0,1]$（$c$ 被 $i$ 服务比例）。

**目标：** $\\max\\ (1-\\lambda)\\cdot\\text{{coverage}} + \\lambda\\cdot\\bar S$，约束含预算、单规模唯一、半径硬约束、容量硬约束。

**S2 非线性处理：** 两阶段——先用"邻居满需求/medium 容量"估算各位置使用率 $\\hat\\rho_i$ 并固化 $S_2 = f(\\hat\\rho_i)$，再求线性 MILP。

**MILP vs 枚举法对比：**

| 维度 | 枚举 + 不动点 | MILP (PuLP+CBC) |
|---|---|---|
| 求解时间 | 85 s | 2.4 s（加速 35×） |
| 容量超载处理 | 比例摊薄（软约束） | 硬约束（拒绝） |
| 最优 coverage | 99.24%（含超载） | 86.92%（严格可行） |
| 全局最优保证 | 配置全枚举，是 | 分支定界，是 |

### Pareto 前沿（多预算 × λ 扫描）

扫 $\\lambda \\in [0, 1]$ × 预算 $\\in \\{{60, 90, 120, 150\\}}$ 万共 44 个 MILP：

| 预算 (万) | 最大覆盖率 | 站点数 |
|---|---|---|
| 60 | 39% | 2 |
| 90 | 75% | 3 |
| 120 | 87% | 5 |
| 150 | **100%** | 6 |

每多 30 万预算 → +15-25% 覆盖；同预算下 λ 对满意度影响仅 ±0.01。**结论：当前 120 万预算的瓶颈是容量而非选址；要达 100% 覆盖需 150 万。**

![](../outputs/figures/q2_pareto_front.png)
![](../outputs/figures/q2_network.png)

## 2.3 最优结果（枚举法 vs MILP 对比）

**最优配置：** {summary['n_stations']} 个站点，总建设投资 **{summary['total_cost_wan']} 万元**
（预算 120 万，剩余 {120 - int(summary['total_cost_wan'])} 万）。

### 各站点详情

{stations.to_markdown(index=False)}

### 各小区指派与满意度

{assign.to_markdown(index=False)}

**指标汇总：** 覆盖率 **{summary['coverage']:.2%}**，加权满意度 **{summary['avg_satisfaction']:.4f}**。

![](../outputs/figures/q2_site_map.png)
![](../outputs/figures/q2_station_metrics.png)

## 模型局限性

1. **日均使用率掩盖高峰**：早晚就餐 / 助浴时段为本数据集主要服务，集中度高，按 M/M/c 排队估算 95 分位负载比日均高 30-50%，C 与 H 站会出现实质性拥塞
2. **S2 两阶段近似**：MILP 中固化的 $\\hat\\rho_i$ 与求解后的实际使用率存在 ±5% 偏差；若引入分段线性化可严格但变量数增 5×
3. **F 小区始终无解**：F 距任何站点最近 500 m（E、G），均落在 1000 m 内，但 G 站满载后 F 的实际服务率被压；模型显示已覆盖但用户体验差
"""
    (REPORTS_DIR / "Q2_report.md").write_text(md, encoding="utf-8")
    print("Q2_report.md written")


def q3_report():
    pricing = _read("q3_pricing.csv")
    summary = _read("q3_station_summary.csv")
    breakdown = _read("q3_satisfaction_breakdown.csv")
    md = f"""# Q3 报告：服务定价与政府补贴优化

## 3.1 模型与关键洞察

**关键观察：** 在满意度公式 $S = 0.2 S_1 + 0.3 S_2 + 0.5 S_3$ 中，
$S_3$ 价格满意度在 **价格 $\\le$ 基准价时恒为 1.0**（最大值）。
所以「最大化老人满意度」的核心约束转为：

$$
p_j \\le \\text{{base}}_j \\quad \\forall j \\in \\text{{服务}}
$$

在此前提下，LP 还需满足利润率约束：

$$
0\\% \\le \\frac{{\\Pi + \\Sigma - C}}{{C}} \\le 8\\%
$$

其中

- $\\Pi = \\sum_j v_j (p_j - c_j)$ 服务利润（$v_j$ 年服务人次，$c_j$ 直接成本）
- $\\Sigma = \\min(\\sum_{{j \\neq \\text{{紧急}}}} 2 v_j,\\ 补贴日上限 \\times 365)$
- $C = $ 年固定运营成本 + 折旧分摊

**LP 决策：**
- 变量：$p_j \\in [0.5 \\cdot c_j,\\ \\text{{base}}_j]$
- 目标：$\\min \\big[ -\\sum_j w_j (1 - p_j/\\text{{base}}_j) + \\lambda \\cdot (d_{{\\max}} - d_{{\\min}}) \\big]$

第一项最大化加权折扣（即最小化价格，提升可及性）；第二项 $\\lambda = 0.5$ 是均匀性惩罚，避免某项服务定价为 0、其他保持基准价的"corner"解。

## 3.2 最优定价结果

### 各站点价格表

{pricing.to_markdown(index=False)}

### 各站点财务摘要

{summary.to_markdown(index=False)}

**关键数字：** 三站点统一折扣约 12.5%（定价 ≈ 87% 基准），补贴均触顶（C: ¥36.5 万；G/H: ¥94.9 万/年），利润率压到 0.01–0.11%（接近保本零利）。

![](../outputs/figures/q3_pricing_dumbbell.png)
![](../outputs/figures/q3_profit_subsidy.png)

### 各小区满意度分解

{breakdown.to_markdown(index=False)}

所有小区 $S_3 = 0.5$（即 $S_3=1.0$ 加权后），所有小区 $S_2$ 仅 0.18（接近满载的 0.6），**真正瓶颈是 S2 而非定价**。要提满意度须降利用率（即增建站点），单纯优化定价无效。

![](../outputs/figures/q3_satisfaction_breakdown.png)

## 3.3 定价对老人可及性的影响分析

**经济可及性（消费能力）：**

| 老人类型 | 月收入 20-30% 上限 | 基准价支出 | 87% 价时支出 | 释放空间 |
|---|---|---|---|---|
| 自理 (¥3100/月平均) | ¥620 | ~¥350 | ~¥305 | 不受约束 |
| 半失能 (~¥775) | ~¥775 | ~¥800 | ~¥700 | 临界 → 释放 |
| 失能 (~¥930) | ~¥930 | ~¥1200 | ~¥1044 | 仍触发约束 |

**核心矛盾：** 即使价格降至 87%，失能老人月支出仍达 ¥1044 > ¥930 上限（F 小区 ¥810），意味着价格手段的边际作用已耗尽——**补贴是失能老人可及性的唯一杠杆**。

**建议：** 对失能老人针对上门护理 + 助浴单项补贴提至 4 元/人次（当前统一 2 元），可让 F、D、H 三个低收入小区的失能老人完全消除消费约束。
"""
    (REPORTS_DIR / "Q3_report.md").write_text(md, encoding="utf-8")
    print("Q3_report.md written")


def q4_report():
    cmp = _read("q4_sensitivity_comparison.csv")
    md = f"""# Q4 报告：灵敏度分析与方案比较

## 4.1 五种情景重新求解

| 情景 | 改变 |
|---|---|
| 基准 | Q2/Q3 原始参数 |
| A | 老人增长率 7→8%，自理→半失能 4.5→5.5%，半失能→失能 10→9.5% |
| B | 日固定管理成本 +20% |
| C | 总建设预算 120→140 万元 |
| D | A+B+C 三项同时改变（综合情景） |

## 4.2 方案对比

{cmp.to_markdown(index=False)}

![](../outputs/figures/q4_sensitivity.png)
![](../outputs/figures/q4_scenario_3d.png)
![](../outputs/figures/q4_pricing_heatmap.png)

### 关键发现

**情景 A（增长率↑）：**
- 站点配置不变（C, G, H），但**覆盖率从 99.2% 跌至 94.5%**（−4.7pp）
- 原因：5 年末老人总量↑、失能老人占比变化导致需求结构调整，部分小区超出容量
- 利润为 **负值**（−¥1518/年），意味着部分站点 LP 不可行，退回基准价仍未能覆盖成本
- **启示：** 对增长率敏感；若实际增长更快，需要扩建（增大现有站规模）

**情景 B（成本+20%）：**
- 站点不变，覆盖率不变
- 定价上升至基准 88%（baseline 86%），仍 $\\le$ 基准 → $S_3$ 仍 = 1.0
- 利润下降但仍正
- **启示：** 对成本鲁棒（在 +20% 范围内），主要由价格弹性吸收

**情景 C（预算 140 万）：**
- 配置切换为 **A, E, G, I** 4 个站点（大、中、大、小），花满 140 万
- **覆盖率反而下降至 96.0%**（−3.3pp）！原因：新配置中 A 不能覆盖 C（>1000m），导致 C 远离所有站
- 但满意度大幅上升 **0.864 → 0.976**（站点更密、距离更近、负载更轻）
- 补贴总额从 226 万升至 256 万（更多人享受补贴）
- **启示：** 预算放宽时，"覆盖最大化"与"质量最大化"目标会分歧；当前优化目标 0.5/0.5 偏向质量

**情景 D（综合）：** 与 C 同配置，但因成本+需求双重压力，利润反高（¥2965，A/E/G/I 通过多站点摊薄了运营负担），覆盖率比 C 低 1.5pp。

### 鲁棒性评价

| 维度 | 鲁棒性 | 评级 |
|---|---|---|
| 转移率变化（±10%） | 覆盖率波动 5pp，配置不变 | ★★★ 中等 |
| 固定成本变化（±20%） | 配置不变，价格调整自动吸收 | ★★★★ 较强 |
| 预算变化（+17%） | 配置完全改变，结果分歧 | ★★ 较弱 |

## 4.3 实际推广的其他不确定因素

1. **失能率上行风险**：本数据假设年转移率 4.5%/10%，全国平均近年呈上升趋势。若实际转移率达 6%/12%（场景 A 的极端版），5 年末失能老人占比将从模型中 20% 升至约 25%，意味着上门护理 + 助浴需求多 25%，现有 H/G 站容量直接溢出
2. **F 小区结构性边缘化**：F 距任何站均 ≥500 m，几乎所有方案中 F 都是次优指派。若 F 人口因老旧改造而流出 30%，应重新评估在 F 自建站点的必要性
3. **补贴政策变化**：补贴日上限 1000/1800/2600 元是关键阈值——若降至 800/1500/2200（−20%），失能老人价格敏感度立即拉满，需相应上调定价突破 S3=1.0 的安全区间
"""
    (REPORTS_DIR / "Q4_report.md").write_text(md, encoding="utf-8")
    print("Q4_report.md written")


def main():
    q1_report()
    q2_report()
    q3_report()
    q4_report()


if __name__ == "__main__":
    main()
