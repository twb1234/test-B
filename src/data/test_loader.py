from src.data.loader import load_community_basics, load_distance_matrix


def test_smoke():
    cb = load_community_basics()
    assert len(cb) == 10, f"expected 10, got {len(cb)}"
    assert cb.loc["A", "elders_60"] == 712
    assert cb.loc["A", "self_care"] == 496
    assert cb.loc["J", "income_per_capita"] == 3200
    dm = load_distance_matrix()
    assert dm.shape == (10, 10)
    assert dm.loc["A", "B"] == 600
    assert dm.loc["A", "A"] == 0
    assert dm.loc["F", "A"] == 1800
    print("loader smoke OK")


if __name__ == "__main__":
    test_smoke()
