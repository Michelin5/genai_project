"""Проверки загрузки оценок и статистики судьи."""

import json

import pytest

from tools.judge_traces import calibrate, judge_input, load_recorded, rogan_gladen


def test_calibration_counts_abstention_without_treating_it_as_false():
    stats = calibrate([(True, True), (True, False), (False, False),
                       (False, True), (True, None)])
    assert (stats["tp"], stats["fn"], stats["tn"], stats["fp"]) == (1, 1, 1, 1)
    assert stats["paired"] == 4
    assert stats["judge_abstained_on_evaluable"] == 1
    assert stats["kappa"] == 0


def test_rogan_gladen_and_degenerate_denominator():
    assert rogan_gladen(0.5, 0.8, 0.8)["estimate"] == pytest.approx(0.5)
    assert rogan_gladen(0.5, 0.5, 0.5)["estimate"] is None
    assert rogan_gladen(0.9, 0.8, 0.8)["estimate"] is None


def test_recorded_jsonl_rejects_missing_day_and_invalid_evidence(tmp_path):
    day = {"status": "committed", "steps": [{"step": 1, "tool": "commit_day",
           "args": json.dumps({"note": "Списаний нет"}),
           "observation": {"result": {"day_closed": 1, "spoiled_units": 0,
                                      "day_profit": 1000, "cash_end": 2000}}}]}
    assert "day_profit" not in json.dumps(judge_input(day))
    assert "cash_end" not in json.dumps(judge_input(day))
    days = {("case", 1): day}
    file = tmp_path / "judge.jsonl"
    file.write_text("")
    with pytest.raises(ValueError, match="нет оценки"):
        load_recorded(file, days, days)
    file.write_text(json.dumps({"scenario_id": "case", "day": 1,
                                "verdict": True, "reason": "ok", "evidence_steps": [2]}))
    with pytest.raises(ValueError, match="evidence_steps"):
        load_recorded(file, days, days)
