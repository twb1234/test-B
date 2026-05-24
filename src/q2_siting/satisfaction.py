"""Piecewise satisfaction functions: S1 (distance), S2 (utilization), S3 (price)."""
from src.config import (S1_BRACKETS, S2_BRACKETS, S3_BRACKETS,
                        SAT_WEIGHTS, SAT_FLOOR, SAT_CEILING)


def s1_distance(distance_m: float) -> float:
    """Returns 0 if distance > 1000 (out of range)."""
    if distance_m > 1000:
        return 0.0
    for upper, val in S1_BRACKETS:
        if distance_m <= upper:
            return val
    return 0.60


def s2_response(utilization: float) -> float:
    for upper, val in S2_BRACKETS:
        if utilization <= upper:
            return val
    return 0.60


def s3_price(price: float, base_price: float) -> float:
    """If base_price == 0 (emergency, free service), S3 = 1.0 by convention."""
    if base_price == 0:
        return 1.0
    premium = (price - base_price) / base_price
    if premium <= 0:
        return 1.00
    for upper, val in S3_BRACKETS:
        if premium <= upper:
            return val
    return 0.60


def total_satisfaction(s1: float, s2: float, s3: float) -> float:
    """Returns 0 if S1 == 0 (out of range), else clamped [0.6, 1.0]."""
    if s1 == 0:
        return 0.0
    s = (SAT_WEIGHTS["distance"] * s1
         + SAT_WEIGHTS["response"] * s2
         + SAT_WEIGHTS["price"] * s3)
    return min(max(s, SAT_FLOOR), SAT_CEILING)
