from src.q2_siting.satisfaction import s1_distance, s2_response, s3_price, total_satisfaction


def test_s1():
    assert s1_distance(0) == 1.00
    assert s1_distance(300) == 1.00
    assert s1_distance(301) == 0.90
    assert s1_distance(500) == 0.90
    assert s1_distance(501) == 0.75
    assert s1_distance(650) == 0.75
    assert s1_distance(651) == 0.60
    assert s1_distance(1000) == 0.60
    assert s1_distance(1001) == 0.0


def test_s2():
    assert s2_response(0) == 1.00
    assert s2_response(0.5) == 1.00
    assert s2_response(0.60) == 1.00
    assert s2_response(0.65) == 0.93
    assert s2_response(0.80) == 0.85
    assert s2_response(0.90) == 0.72
    assert s2_response(1.00) == 0.60
    assert s2_response(1.05) == 0.60  # clamped


def test_s3():
    assert s3_price(10, 10) == 1.00
    assert s3_price(9, 10) == 1.00
    assert s3_price(10.5, 10) == 0.90
    assert s3_price(11, 10) == 0.90
    assert s3_price(12, 10) == 0.75
    assert s3_price(13, 10) == 0.60
    # emergency (base=0)
    assert s3_price(0, 0) == 1.00


def test_total_clamp():
    assert total_satisfaction(1.0, 1.0, 1.0) == 1.00
    assert total_satisfaction(0.6, 0.6, 0.6) == 0.60
    # out of range
    assert total_satisfaction(0.0, 1.0, 1.0) == 0.0


if __name__ == "__main__":
    test_s1(); test_s2(); test_s3(); test_total_clamp()
    print("satisfaction tests OK")
