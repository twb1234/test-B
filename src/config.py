"""All competition constants in one place."""
from pathlib import Path

DATA_DIR = Path(r"d:\Edge download\2026年电工杯竞赛赛题\B题")

OUT_DIR = DATA_DIR / "outputs"
TABLES_DIR = OUT_DIR / "tables"
FIGURES_DIR = OUT_DIR / "figures"
REPORTS_DIR = DATA_DIR / "reports"

COMMUNITIES = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]

ELDER_TYPES = ["self_care", "semi_disabled", "disabled"]
ELDER_CN = {"self_care": "自理", "semi_disabled": "半失能", "disabled": "失能"}

SERVICES = ["meal", "day_care", "home_nursing", "rehab", "bathing", "emergency"]
SERVICES_CN = {
    "meal": "助餐", "day_care": "日间照料", "home_nursing": "上门护理",
    "rehab": "康复理疗", "bathing": "助浴", "emergency": "紧急救助",
}

MONTHLY_DEMAND = {
    "meal":         [14,   20,  22],
    "day_care":     [8,    14,  18],
    "home_nursing": [0,    6,   12],
    "rehab":        [2,    4,   6],
    "bathing":      [0,    2,   4],
    "emergency":    [0.15, 1.0, 3.0],
}

BASE_PRICE = {
    "meal": 10, "day_care": 20, "home_nursing": 30,
    "rehab": 28, "bathing": 25, "emergency": 0,
}

DIRECT_COST = {
    "meal": 8, "day_care": 16, "home_nursing": 24,
    "rehab": 23, "bathing": 20, "emergency": 8,
}

CONSUMPTION_RATIO = {"self_care": 0.20, "semi_disabled": 0.25, "disabled": 0.30}

TRANSITION = {
    "death_rate": 0.05,
    "self_to_semi": 0.045,
    "semi_to_disabled": 0.10,
    "new_entrant_rate": 0.07,
}

SCALES = {
    "small":  {"build_wan": 18, "daily_fixed": 2000, "daily_cap": 1000, "subsidy_cap": 1000},
    "medium": {"build_wan": 32, "daily_fixed": 3200, "daily_cap": 2000, "subsidy_cap": 1800},
    "large":  {"build_wan": 45, "daily_fixed": 4400, "daily_cap": 3000, "subsidy_cap": 2600},
}
SCALE_NAMES = ["small", "medium", "large"]
SCALE_CN = {"small": "小型", "medium": "中型", "large": "大型"}

DEPRECIATION_YEARS = 20
SERVICE_RADIUS_M = 1000
BUDGET_WAN_Q2 = 120
BUDGET_WAN_Q4 = 140
SUBSIDY_PER_PERSON = 2
PROFIT_RATE_MAX = 0.08

# v3 满意度权重：默认由 AHP 计算（src/q2_siting/ahp.py 含一致性比 CR 验证）。
# 设置 USE_AHP_WEIGHTS=False 可强制使用硬编码方案做对比实验。
USE_AHP_WEIGHTS = True
SAT_WEIGHTS_LEGACY = {"distance": 0.2, "response": 0.3, "price": 0.5}


def _load_weights():
    if USE_AHP_WEIGHTS:
        try:
            from src.q2_siting.ahp import get_ahp_weights
            return get_ahp_weights()
        except Exception:
            return SAT_WEIGHTS_LEGACY
    return SAT_WEIGHTS_LEGACY


SAT_WEIGHTS = _load_weights()
SAT_FLOOR, SAT_CEILING = 0.6, 1.0

S1_BRACKETS = [(300, 1.00), (500, 0.90), (650, 0.75), (1000, 0.60)]
S2_BRACKETS = [(0.60, 1.00), (0.75, 0.93), (0.85, 0.85), (0.95, 0.72), (1.00, 0.60)]
S3_BRACKETS = [(0.00, 1.00), (0.10, 0.90), (0.20, 0.75), (float("inf"), 0.60)]
