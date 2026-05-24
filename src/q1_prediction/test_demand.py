from src.q1_prediction.demand_constrained import per_person_constrained_demand


def test_self_care_under_cap():
    """Self-care: theoretical = 14*10 + 8*20 + 0 + 2*28 + 0 = 140+160+56 = 356
    Income 3400, cap 20% = 680, well under -> no scaling."""
    res = per_person_constrained_demand(3400, "self_care")
    assert res["meal"] == 14
    assert res["day_care"] == 8
    assert res["home_nursing"] == 0
    assert res["rehab"] == 2
    assert res["bathing"] == 0


def test_disabled_over_cap():
    """Disabled: theoretical = 22*10+18*20+12*30+6*28+4*25 = 220+360+360+168+100 = 1208
    Income 3400, cap 30% = 1020 -> scale = 1020/1208 ≈ 0.8444
    meal expected: floor(22 * 0.8444) = floor(18.577) = 18"""
    res = per_person_constrained_demand(3400, "disabled")
    assert res["meal"] == 18, f"got {res['meal']}"
    assert res["day_care"] == 15, f"got {res['day_care']}"  # floor(18*0.844)=15
    assert res["emergency"] == 3  # untouched (free service)


def test_emergency_always_floor():
    """Emergency demand is float; per-person freq must be integer."""
    res = per_person_constrained_demand(3400, "self_care")
    assert res["emergency"] == 0  # floor(0.15)
    res = per_person_constrained_demand(3400, "semi_disabled")
    assert res["emergency"] == 1  # floor(1.0)


if __name__ == "__main__":
    test_self_care_under_cap()
    test_disabled_over_cap()
    test_emergency_always_floor()
    print("constrained demand tests OK")
