"""Сравнить рубрики v0/v1 с согласованной человеческой разметкой."""

import json
from pathlib import Path

from judge_traces import calibrate, load_days, load_labels, load_recorded


ROOT = Path(__file__).resolve().parent.parent / "labels"


def evaluate(split, version):
    days = load_days(ROOT / f"{split}_traces.jsonl")
    labels = load_labels(ROOT / f"{split}_human.jsonl", days)
    judges = load_recorded(ROOT / f"judge_{version}_{split}.jsonl", days, labels)
    metrics = calibrate((label, judges[key]["verdict"]) for key, label in labels.items())
    metrics["errors"] = [{"scenario_id": key[0], "day": key[1],
                           "human": label, "judge": judges[key]["verdict"],
                           "reason": judges[key]["reason"],
                           "evidence_steps": judges[key]["evidence_steps"]}
                          for key, label in labels.items()
                          if label is not None and judges[key]["verdict"] is not None
                          and label != judges[key]["verdict"]]
    return metrics


def main():
    report = {"calibration_v0": evaluate("cal", "v0"),
              "holdout_v0": evaluate("holdout", "v0"),
              "holdout_v1": evaluate("holdout", "v1")}
    path = ROOT / "p2_judge_iteration.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    for name, metrics in report.items():
        print(name, {key: metrics[key] for key in ("paired", "tp", "fp", "tn", "fn", "agreement", "kappa")})


if __name__ == "__main__":
    main()
