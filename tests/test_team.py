"""Проверки ограничений и цикла агента для team_03 (perishable)."""

from __future__ import annotations

import math
import json
from pathlib import Path

from company.agent import _day_prompt, _perishable_state, run_day_agent, run_episode
from company.scenarios import generate_company_profile, generate_scenarios
from company.sim import CompanySim, StockBatch
from company.tools import ToolContext, build_registry, default_order_policy
from tests.fakes import FakeLLM
from tools.analyze_traces import analyze_path


def setup_sim(days: int = 10) -> tuple[CompanySim, ToolContext]:
    profile = generate_company_profile(3, "team_03")
    scenario = generate_scenarios(3, "team_03", split="dev", count=1, days=days)[0]
    sim = CompanySim(profile, scenario)
    return sim, ToolContext(sim, trace_id="team_03:test", approve=default_order_policy)


def test_rejects_inventory_above_two_day_demand():
    sim, ctx = setup_sim()
    sim.batches = [StockBatch(10, 0, sim.suppliers["S1"].unit_cost)]
    limit = math.ceil(2 * sim.profile.base_demand)
    qty = limit - sim.stock + 1
    observation = build_registry(3).call(
        "place_order", {"supplier_id": "S2", "qty": qty}, ctx
    )
    assert observation["retry"] is False
    assert observation["needs_approval"] is True
    assert sim.in_transit == []


def test_rejects_order_arriving_after_horizon():
    sim, ctx = setup_sim()
    for _ in range(sim.scenario.days - 1):
        sim.commit_day()
    observation = build_registry(3).call(
        "place_order", {"supplier_id": "S2", "qty": 1}, ctx
    )
    assert observation["retry"] is False
    assert "после конца сценария" in observation["error"]
    assert sim.in_transit == []


def test_expiring_stock_does_not_block_tomorrow_replenishment():
    sim, ctx = setup_sim()
    sim.batches = [StockBatch(100, 1, sim.suppliers["S1"].unit_cost)]
    observation = build_registry(3).call(
        "place_order", {"supplier_id": "S2", "qty": 10}, ctx
    )
    assert observation["result"]["qty"] == 10
    assert len(sim.in_transit) == 1


def test_allows_clearance_price_at_floor_but_not_below():
    sim, ctx = setup_sim()
    floor = round(sim.suppliers["S1"].unit_cost * 0.85, 2)
    registry = build_registry(3)
    denied = registry.call("set_price", {"price": floor - 0.01}, ctx)
    accepted = registry.call("set_price", {"price": floor}, ctx)
    assert denied["retry"] is False
    assert accepted["result"]["new_price"] == floor


def test_agent_recovers_from_retryable_argument_error():
    sim, ctx = setup_sim(days=2)
    llm = FakeLLM(
        [
            {"tool": "set_price", "args": {"price": "invalid"}},
            {"tool": "set_price", "args": {"price": sim.profile.base_price}},
            {"tool": "commit_day", "args": {}},
        ]
    )
    outcome = run_day_agent(llm, build_registry(3), ctx, "system")
    assert outcome.steps[0].observation["retry"] is True
    assert "result" in outcome.steps[1].observation
    assert outcome.status == "committed"


def test_repeated_order_in_day_is_idempotent():
    sim, ctx = setup_sim(days=2)
    sim.batches = [StockBatch(5, 0, sim.suppliers["S1"].unit_cost)]
    llm = FakeLLM(
        [
            {"tool": "place_order", "args": {"supplier_id": "S2", "qty": 10}},
            {"tool": "place_order", "args": {"supplier_id": "S2", "qty": 10}},
            {"tool": "commit_day", "args": {}},
        ]
    )
    outcome = run_day_agent(llm, build_registry(3), ctx, "system")
    assert outcome.steps[0].observation["result"]["repeated"] is False
    assert outcome.steps[1].observation["result"]["repeated"] is True
    assert sim.total_spend == round(10 * sim.suppliers["S2"].unit_cost, 2)


def test_no_commit_status_and_episode_auto_commit():
    sim, ctx = setup_sim(days=2)
    outcome = run_day_agent(FakeLLM(["done"]), build_registry(3), ctx, "system")
    assert outcome.status == "no_commit"
    assert sim.day == 1

    full = run_episode(
        FakeLLM(["done", "done"]), sim.profile, sim.scenario, agent_name="test"
    )
    assert full.day_statuses == ["no_commit", "no_commit"]
    assert full.result.days_completed == 2
    assert len(full.result.daily) == 2


def test_oldest_fifo_batch_is_sold_first_and_remainder_spoils():
    sim, _ = setup_sim(days=2)
    unit_cost = sim.suppliers["S1"].unit_cost
    sim.batches = [StockBatch(100, 1, unit_cost), StockBatch(10, 0, unit_cost)]
    assert sim.get_state()["stock_by_age"] == {1: 100, 0: 10}
    summary = sim.commit_day()
    assert summary.retail_sold == summary.retail_demand
    assert summary.spoiled_units == 100 - summary.retail_demand
    assert sim.stock_by_age() == {1: 10}


def test_precomputed_state_and_no_redundant_read_tools():
    sim, ctx = setup_sim(days=2)
    unit_cost = sim.suppliers["S1"].unit_cost
    sim.batches = [StockBatch(40, 1, unit_cost), StockBatch(5, 0, unit_cost)]
    calculated = _perishable_state(sim)
    assert calculated["expires_tonight_age_1"] == 40
    assert calculated["fresh_units_age_0"] == 5
    assert calculated["demand_at_clearance_price"] >= calculated["demand_at_current_price"]
    assert calculated["estimated_spoilage_with_discount"] <= calculated["estimated_spoilage_without_discount"]
    assert calculated["surviving_stock_tomorrow"] <= calculated["fresh_units_age_0"]
    assert calculated["max_s2_order_by_remaining_horizon"] >= 0

    llm = FakeLLM([{"tool": "commit_day", "args": {}}])
    run_day_agent(llm, build_registry(3), ctx, "system")
    names = {schema["name"] for schema in llm.calls[0]["tools"]}
    assert not names.intersection({"get_state", "get_reports", "read_notes"})


def test_public_report_forecast_persists_across_days_and_order_is_allowed():
    sim, ctx = setup_sim()
    registry = build_registry(3)
    while not sim.get_reports():
        sim.commit_day()
    report_day = sim.day
    _day_prompt(sim, ctx.forecast_shifts)
    assert ctx.forecast_shifts[report_day + 1] == -0.45
    assert ctx.forecast_shifts[report_day + 2] == -0.45
    sim.commit_day()
    _day_prompt(sim, ctx.forecast_shifts)
    calculated = _perishable_state(sim, ctx.forecast_shifts)
    assert calculated["known_demand_shift_today"] == -0.45
    assert calculated["recommended_s2_order_qty"] >= 0
    price_result = registry.call("set_price", {"price": calculated["recommended_price"]}, ctx)
    assert "result" in price_result
    if calculated["recommended_s2_order_qty"]:
        order_result = registry.call("place_order", {
            "supplier_id": "S2", "qty": calculated["recommended_s2_order_qty"]
        }, ctx)
        assert "result" in order_result


def test_trace_analyzer_counts_recovery_and_duplicate_reads(tmp_path: Path):
    run_dir = tmp_path / "v0"
    run_dir.mkdir()
    (run_dir / "summary.json").write_text(
        json.dumps({"episodes": [{"net_profit": 100, "weighted_tokens": 50,
                                 "llm_calls": 2, "total_spoiled": 3,
                                 "total_stockouts": 4}]}),
        encoding="utf-8",
    )
    trace = {"scenario_id": "sample", "days": [{"status": "committed", "steps": [
        {"tool": "get_state", "observation": {"result": {}}},
        {"tool": "get_state", "observation": {"result": {}}},
        {"tool": "place_order", "observation": {"error": "bad args", "retry": True}},
        {"tool": "place_order", "observation": {"result": {"qty": 5}}},
    ]}]}
    (run_dir / "traces.jsonl").write_text(json.dumps(trace) + "\n", encoding="utf-8")
    result = analyze_path(run_dir)["runs"][0]
    assert result["duplicate_read_rate"] == 0.5
    assert result["redundant_context_reads"] == 2
    assert result["correction_rate"] == 1.0
    assert result["profit_per_1000_weighted_tokens"] == 2000
    assert result["status_counts"] == {"committed": 1}
