import numpy as np
import pandas as pd
from src.config import TRANSITION
from src.q1_prediction.population import project_one_year, project_five_years


def test_single_step_conservation():
    """Total change in one year = +7% new - 5% death = +2% net (approx)."""
    state = np.array([100.0, 50.0, 30.0])  # total 180
    next_state = project_one_year(state)
    total_next = next_state.sum()
    # New entrants 7% × 180 = 12.6; death 5% × 180 = 9; net = +3.6 -> 183.6
    assert abs(total_next - 183.6) < 0.01, f"got {total_next}"


def test_disability_increases():
    """Disabled count should monotonically increase (no recovery, only inflow + 5% death)."""
    state = np.array([100.0, 50.0, 30.0])
    n = project_one_year(state)
    # D_next = 30 * 0.95 + 50 * 0.10 = 28.5 + 5 = 33.5
    assert abs(n[2] - 33.5) < 0.001


def test_five_year_shape():
    df0 = pd.DataFrame({
        "self_care": [100, 200],
        "semi_disabled": [50, 100],
        "disabled": [30, 60]
    }, index=["A", "B"])
    res = project_five_years(df0, years=5)
    assert set(res.keys()) == {0, 1, 2, 3, 4, 5}
    assert all(r.shape == (2, 3) for r in res.values())


if __name__ == "__main__":
    test_single_step_conservation()
    test_disability_increases()
    test_five_year_shape()
    print("population tests OK")
