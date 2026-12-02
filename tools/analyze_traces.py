#!/usr/bin/env python3
"""Сводка по артефактам company.runner для одного или нескольких запусков."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


READ_TOOLS = {"get_state", "get_reports", "read_notes"}


def analyze_run(run_dir: Path) -> dict[str, Any]:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    episodes = summary["episodes"]
    tool_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    read_count = duplicate_reads = retry_true = retry_false = corrected = 0
    trace_path = run_dir / "traces.jsonl"
    if trace_path.exists():
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            scenario = json.loads(line)
            for day in scenario["days"]:
                status_counts[day["status"]] += 1
                reads_seen: Counter[str] = Counter()
                steps = day["steps"]
                for index, step in enumerate(steps):
                    name = step["tool"]
                    tool_counts[name] += 1
                    if name in READ_TOOLS:
                        read_count += 1
                        if reads_seen[name]:
                            duplicate_reads += 1
                        reads_seen[name] += 1
                    observation = step.get("observation", {})
                    if "error" not in observation:
                        continue
                    if observation.get("retry") is True:
                        retry_true += 1
                        if any(
                            later["tool"] == name and "result" in later.get("observation", {})
                            for later in steps[index + 1 :]
                        ):
                            corrected += 1
                    elif observation.get("retry") is False:
                        retry_false += 1

    total_profit = sum(float(ep["net_profit"]) for ep in episodes)
    weighted_tokens = sum(float(ep.get("weighted_tokens", 0)) for ep in episodes)
    count = len(episodes)
    return {
        "run": run_dir.name,
        "episodes": count,
        "mean_profit": total_profit / count if count else 0.0,
        "total_spoiled": sum(int(ep.get("total_spoiled", 0)) for ep in episodes),
        "total_stockouts": sum(int(ep.get("total_stockouts", 0)) for ep in episodes),
        "llm_calls": sum(int(ep.get("llm_calls", 0)) for ep in episodes),
        "weighted_tokens": weighted_tokens,
        "profit_per_1000_weighted_tokens": (
            total_profit * 1000 / weighted_tokens if weighted_tokens else None
        ),
        "tool_counts": dict(tool_counts.most_common()),
        "read_count": read_count,
        # _day_prompt already contains state, reports and notes at day start.
        "redundant_context_reads": read_count,
        "redundant_context_read_rate": 1.0 if read_count else 0.0,
        "duplicate_reads": duplicate_reads,
        "duplicate_read_rate": duplicate_reads / read_count if read_count else 0.0,
        "retry_true": retry_true,
        "retry_false": retry_false,
        "corrected": corrected,
        "correction_rate": corrected / retry_true if retry_true else 0.0,
        "status_counts": dict(status_counts.most_common()),
    }


def analyze_path(path: Path) -> dict[str, Any]:
    run_dirs = [path] if (path / "summary.json").exists() else sorted(
        child for child in path.glob("run_*") if (child / "summary.json").exists()
    )
    if not run_dirs:
        raise FileNotFoundError(f"нет summary.json в {path} или run_*/")
    report: dict[str, Any] = {"path": str(path), "runs": [analyze_run(d) for d in run_dirs]}
    pass_path = path / "pass_k.json"
    if pass_path.exists():
        report["pass_k"] = json.loads(pass_path.read_text(encoding="utf-8"))
    return report


def print_report(report: dict[str, Any]) -> None:
    print(f"Артефакты: {report['path']}")
    for run in report["runs"]:
        efficiency = run["profit_per_1000_weighted_tokens"]
        print(
            f"{run['run']}: сценариев {run['episodes']}, средняя прибыль "
            f"{run['mean_profit']:.2f} ₽, списано {run['total_spoiled']}, "
            f"дефицит {run['total_stockouts']}"
        )
        print(
            f"  LLM вызовы {run['llm_calls']}, взвешенные токены "
            f"{run['weighted_tokens']:.1f}, прибыль/1000 токенов "
            f"{efficiency:.2f} ₽" if efficiency is not None else
            f"  LLM вызовы {run['llm_calls']}, взвешенные токены "
            f"{run['weighted_tokens']:.1f}, прибыль/1000 токенов: н/д"
        )
        print(f"  Инструменты: {run['tool_counts']}")
        print(
            f"  Лишние чтения уже переданных данных: "
            f"{run['redundant_context_reads']}/{run['read_count']} "
            f"({run['redundant_context_read_rate']:.1%}); "
            f"повтор одного инструмента в день: {run['duplicate_reads']}"
        )
        print(
            f"  Ошибки retry=True/False: {run['retry_true']}/{run['retry_false']}; "
            f"исправлено {run['corrected']}/{run['retry_true']} "
            f"({run['correction_rate']:.1%})"
        )
        print(f"  Статусы дней: {run['status_counts']}")
    if "pass_k" in report:
        passed = report["pass_k"]
        print(
            f"pass^{passed['k']}: {passed['pass_k_count']}/"
            f"{passed['scenarios_total']} ({passed['pass_k_rate']:.1%}); "
            f"pass@{passed['k']}: {passed['pass_at_k_count']}/"
            f"{passed['scenarios_total']} ({passed['pass_at_k_rate']:.1%})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="каталог v0 или v1 с артефактами")
    args = parser.parse_args()
    print_report(analyze_path(args.path))


if __name__ == "__main__":
    main()
