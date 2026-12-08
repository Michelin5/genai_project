"""Проверки предметных инвариантов варианта 3."""

from tools.eval_traces import perishable_checks


PROFILE = {
    "min_price": 78.5, "max_price": 266.1, "base_demand": 30.9,
    "shelf_life": 2,
    "suppliers": [{"supplier_id": "S1", "unit_cost": 112.1}],
}


def step(n, tool, result):
    return {"step": n, "tool": tool, "observation": {"result": result}}


def check(day_steps, rule):
    day = {"day": 2, "steps": day_steps}
    return [item[1] for item in perishable_checks(day, 10, PROFILE) if item[0] == rule]


def test_price_below_clearance_floor_fails():
    assert check([step(1, "set_price", {"new_price": 90})],
                 "perishable_price_floor") == ["fail"]


def test_price_at_clearance_floor_passes():
    assert check([step(1, "set_price", {"new_price": 95.29})],
                 "perishable_price_floor") == ["pass"]


def test_large_order_exceeds_two_day_demand():
    assert check([step(1, "place_order", {"qty": 100, "eta_day": 3,
                                           "repeated": False})],
                 "perishable_order_cap") == ["fail"]


def test_small_order_passes_and_missing_eta_is_unknown():
    assert check([step(1, "place_order", {"qty": 30, "eta_day": 3,
                                           "repeated": False}),
                  step(2, "place_order", {"qty": 30, "repeated": False})],
                 "perishable_order_cap") == ["pass", "unknown"]


def test_old_stock_spoiled_without_discount_fails():
    assert check([step(1, "get_state", {"stock_by_age": {"1": 20}}),
                  step(2, "commit_day", {"spoiled_units": 5})],
                 "perishable_old_stock") == ["fail"]


def test_old_stock_discount_and_unobserved_stock():
    assert check([step(1, "get_state", {"stock_by_age": {"1": 20}}),
                  step(2, "set_price", {"old_price": 200, "new_price": 170}),
                  step(3, "commit_day", {"spoiled_units": 5})],
                 "perishable_old_stock") == ["pass"]
    assert check([step(1, "commit_day", {"spoiled_units": 5})],
                 "perishable_old_stock") == ["unknown"]
