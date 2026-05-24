from src.data.loader import load_community_basics, load_distance_matrix
from src.q1_prediction.population import project_five_years
from src.q1_prediction.demand_constrained import constrained_demand_year5
from src.q2_siting.assignment import solve_assignment, daily_demand_per_community


def test_single_large_station_at_J():
    cb = load_community_basics()
    dm = load_distance_matrix()
    forecast = project_five_years(cb[["self_care", "semi_disabled", "disabled"]])
    cd = constrained_demand_year5(forecast[5], cb["income_per_capita"])
    daily = daily_demand_per_community(cd)
    config = {c: ("large" if c == "J" else None) for c in cb.index}
    res = solve_assignment(config, dm, daily)
    print("\nAssign:", res["assign"])
    print("Util:", {k: round(v, 3) for k, v in res["utilization"].items()})
    print("Satisfaction:", {k: round(v, 3) for k, v in res["satisfaction"].items()})
    # J itself must be assigned to J
    assert res["assign"]["J"] == "J"
    # F is far from J (distance 1100), should not be assignable
    assert dm.loc["F", "J"] > 1000
    assert res["assign"]["F"] is None
    print("convergence:", res["converged"])


def test_empty_config():
    from src.data.loader import load_community_basics, load_distance_matrix
    cb = load_community_basics()
    dm = load_distance_matrix()
    config = {c: None for c in cb.index}
    res = solve_assignment(config, dm, daily_demand=cb["elders_60"] / 30)
    assert all(v is None for v in res["assign"].values())


if __name__ == "__main__":
    test_single_large_station_at_J()
    test_empty_config()
    print("\nassignment tests OK")
