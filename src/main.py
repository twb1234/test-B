"""End-to-end pipeline: Q1 → Q2 → Q3 → Q4 → plots → reports.

Usage: python -m src.main
Runtime: ~10-15 min (Q2 + Q4 enumeration dominate).
"""
import importlib
import time

STEPS = [
    ("Q1.1 人口预测", "src.q1_prediction.population"),
    ("Q1.2 理论需求", "src.q1_prediction.demand_theoretical"),
    ("Q1.3 约束需求", "src.q1_prediction.demand_constrained"),
    ("Q2 选址优化 (枚举法)", "src.q2_siting.optimizer"),
    ("Q2 MILP 重塑", "src.q2_siting.optimizer_milp"),
    ("Q2 Pareto 前沿", "src.q2_siting.pareto"),
    ("Q3 定价优化", "src.q3_pricing.pricing"),
    ("Q4 灵敏度", "src.q4_sensitivity.scenarios"),
    ("Q1 可视化", "src.viz.q1_plots"),
    ("Q2 可视化 (含 Pareto)", "src.viz.q2_plots"),
    ("Q2 网络图", "src.viz.network_plot"),
    ("Q3 可视化", "src.viz.q3_plots"),
    ("Q4 可视化", "src.viz.q4_plots"),
    ("Q4 3D 场景图", "src.viz.scenario_3d"),
    ("生成报告", "src.reports"),
]


def main():
    total_t0 = time.time()
    for label, mod in STEPS:
        print(f"\n{'=' * 60}\n  {label}  ({mod})\n{'=' * 60}")
        t0 = time.time()
        m = importlib.import_module(mod)
        if hasattr(m, "main"):
            m.main()
        print(f"  [done in {time.time() - t0:.1f}s]")
    print(f"\n✓ ALL DONE in {time.time() - total_t0:.1f}s")
    print("  outputs/tables/  -> CSV results")
    print("  outputs/figures/ -> PNG plots")
    print("  reports/         -> Markdown reports")


if __name__ == "__main__":
    main()
