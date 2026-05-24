# 十一、附录

## 附录 A：代码模块清单

本文使用 Python 3.11 实现，依赖 `pandas / numpy / scipy / pulp / matplotlib / seaborn / openpyxl / scikit-learn` 等开源库。模块结构如下：

| 模块路径 | 主要功能 |
|---|---|
| `src/config.py` | 常量定义（小区/服务/规模/转移概率/价格） |
| `src/data/loader.py` | 读取附件 1–5 Excel，结构化为 DataFrame |
| `src/q1_prediction/population.py` | Markov 5 年人口递推 |
| `src/q1_prediction/demand_theoretical.py` | 理论月需求计算 |
| `src/q1_prediction/demand_constrained.py` | 消费上限剪枝 |
| `src/q2_siting/satisfaction.py` | 满意度评分（S1/S2/S3 分段函数） |
| `src/q2_siting/assignment.py` | 老人-站点指派 + 容量摊薄 |
| `src/q2_siting/enumerator.py` | 全枚举 + 不动点迭代求解器 |
| `src/q2_siting/optimizer.py` | MILP (PuLP+CBC) 求解器 + Pareto 扫描 |
| `src/q3_pricing/pricing.py` | 站点定价 LP 模型 |
| `src/q4_sensitivity/scenarios.py` | 5 场景批量重解 |
| `src/q4_sensitivity/tornado.py` | 单参数 ± 扰动扫描 |
| `src/viz/*.py` | 18 张可视化生成（含 hub-spoke / streamgraph / tornado 等） |
| `src/paper/build_docx.py` | 本论文 docx 生成主入口 |

## 附录 B：第 5 年末完整约束后月需求矩阵

完整 60 行数据（10 小区 × 6 服务）见随论文一并提交的 `outputs/tables/q1_3_constrained_demand_pivot.csv`。下表展示每个小区"meal + day_care + home_nursing + rehab + bathing + emergency"6 项服务的总月需求次数：

| community | meal | day_care | home_nursing | rehab | bathing | emergency | total |
|---|---|---|---|---|---|---|---|
| A | 12 386 | 8 024 | 2 089 | 2 229 | 657 | 506 | 25 891 |
| B | 10 138 | 6 568 | 1 637 | 1 691 | 459 | 459 | 20 952 |
| C | 16 343 | 10 556 | 2 892 | 2 893 | 862 | 662 | 34 208 |
| D | 8 854 | 5 656 | 1 353 | 1 510 | 309 | 406 | 18 088 |
| E | 13 802 | 8 877 | 2 353 | 2 470 | 740 | 570 | 28 812 |
| F | 7 500 | 4 784 | 1 026 | 1 299 | 257 | 334 | 15 200 |
| G | 15 207 | 9 924 | 2 588 | 2 722 | 814 | 628 | 31 883 |
| H | 9 460 | 5 980 | 1 368 | 1 566 | 311 | 405 | 19 090 |
| I | 12 833 | 8 205 | 2 075 | 2 193 | 692 | 531 | 26 529 |
| J | 11 169 | 7 147 | 1 675 | 1 806 | 464 | 464 | 22 725 |
| **合计** | **117 692** | **75 721** | **19 056** | **20 379** | **5 565** | **4 965** | **243 378** |

## 附录 C：Q2 算法伪代码

```
INPUT: 距离矩阵 D, 需求矩阵 N, 价格 p, 预算 B, 候选规模 K
OUTPUT: 最优站点配置 (config, score)

best_score = -∞
for 配置 cfg in 所有满足 ∑_i B(cfg_i) ≤ B 的可能 (剪枝后):
    # 第 1 步：初始化估计利用率
    ρ_hat[i] = 0.85 for all i in cfg

    # 第 2 步：不动点迭代
    repeat:
        # 老人择优指派
        for 小区 c:
            可达站 = {i : D[c,i] ≤ 1000m and cfg[i] ≠ None}
            z[c] = argmax_{i in 可达站} s(c, i, ρ_hat)

        # 计算实际利用率
        for 站点 i in cfg:
            ρ_new[i] = ∑_{c : z[c]=i} N[c] / Q(cfg[i])

        if max|ρ_new - ρ_hat| < 0.01: break
        ρ_hat = ρ_new
    until 收敛或 30 轮

    # 第 3 步：评分（超载比例摊薄）
    for c: served_frac[c] = min(1, 1/ρ_hat[z[c]])
    coverage = ∑_c N[c] * served_frac[c] / ∑_c N[c]
    avg_sat  = ∑_c s(c, z[c]) * N[c] * served_frac[c] / ∑_c N[c] * served_frac[c]
    score    = λ * coverage + (1-λ) * avg_sat

    if score > best_score:
        best_score = score
        best_cfg = cfg

return (best_cfg, best_score)
```

## 附录 D：满意度评分分段函数

```python
def S1_distance(d_m: float) -> float:
    """距离满意度。"""
    for threshold, score in [(300, 1.0), (500, 0.9),
                              (650, 0.75), (1000, 0.6)]:
        if d_m <= threshold:
            return score
    return 0.0  # >1000m 不在服务范围

def S2_response(rho: float) -> float:
    """响应满意度，由站点利用率 ρ 决定。"""
    for threshold, score in [(0.60, 1.00), (0.75, 0.93), (0.85, 0.85),
                              (0.95, 0.72), (1.00, 0.60)]:
        if rho <= threshold:
            return score
    return 0.60

def S3_price(price_ratio: float) -> float:
    """价格满意度，price_ratio = price / base_price。"""
    if price_ratio <= 1.0:
        return 1.0
    elif price_ratio <= 1.10:
        return 0.9
    elif price_ratio <= 1.20:
        return 0.75
    else:
        return 0.6

def total_satisfaction(s1: float, s2: float, s3: float) -> float:
    """加权总分，截断到 [0.6, 1.0]。"""
    s = 0.2 * s1 + 0.3 * s2 + 0.5 * s3
    return max(0.6, min(1.0, s))
```

## 附录 E：环境与可重现性

| 项 | 配置 |
|---|---|
| Python 版本 | 3.11.x (CPython, 64-bit) |
| 操作系统 | Windows 11 Pro for Workstations |
| 数值库 | numpy 1.26 / pandas 2.2 / scipy 1.13 |
| 优化库 | PuLP 2.8 + CBC 2.10 (默认求解器) |
| 可视化 | matplotlib 3.9 / seaborn 0.13 |
| 文档生成 | python-docx 1.2 |
| 总运行时间 | Q1 < 1 s；Q2 枚举 85 s / MILP 2.4 s；Q3 全 LP < 1 s；Q4 全链路 ≈ 12 min |

运行入口：

```
python -m src.q1_prediction.population        # Q1
python -m src.q2_siting.optimizer             # Q2
python -m src.q3_pricing.pricing              # Q3
python -m src.q4_sensitivity.scenarios        # Q4
python -m src.paper.build_docx                # 生成本论文
```
