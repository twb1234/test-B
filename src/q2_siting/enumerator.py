"""Enumerate all feasible (site, scale) configurations under budget."""
from itertools import product
from src.config import COMMUNITIES, SCALES, SCALE_NAMES, BUDGET_WAN_Q2


def enumerate_feasible_configs(budget_wan: float = BUDGET_WAN_Q2):
    """Generator: yields (config_dict, total_build_cost_wan).
    config_dict maps community -> scale_name or None."""
    options = [None] + SCALE_NAMES  # 4 choices per site
    for combo in product(options, repeat=len(COMMUNITIES)):
        cost = sum(SCALES[s]["build_wan"] for s in combo if s is not None)
        if 0 < cost <= budget_wan:
            yield dict(zip(COMMUNITIES, combo)), cost


def count_configs(budget_wan: float = BUDGET_WAN_Q2) -> int:
    return sum(1 for _ in enumerate_feasible_configs(budget_wan))


if __name__ == "__main__":
    import time
    t0 = time.time()
    n = count_configs(120)
    print(f"Feasible under 120万: {n} configs ({time.time()-t0:.2f}s)")
    n140 = count_configs(140)
    print(f"Feasible under 140万: {n140} configs")
