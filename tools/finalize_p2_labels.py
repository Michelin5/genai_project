"""Собрать эталон после независимой разметки и ручного разбора расхождений."""

import csv
import json
from pathlib import Path

from compare_human_labels import VALUES, agreement, read


ROOT = Path(__file__).resolve().parent.parent / "labels"


def keys(path):
    with path.open(newline="") as file:
        return [(row["scenario_id"], int(row["day"])) for row in csv.DictReader(file)]


def main():
    first = read(ROOT / "kazitsin_blind.csv")
    second = read(ROOT / "kolos_blind.csv")
    stats = agreement(first, second)
    consensus_path = ROOT / "consensus_template.csv"
    if not consensus_path.exists():
        raise ValueError("сначала запустите compare_human_labels.py и разберите расхождения")
    consensus = {}
    with consensus_path.open(newline="") as file:
        for row in csv.DictReader(file):
            key = (row["scenario_id"], int(row["day"]))
            label = row["label"].strip().lower()
            if label not in VALUES:
                raise ValueError(f"нет согласованной метки для {key}")
            reason = row.get("reason", "").strip()
            if first[key] != second[key] and not reason:
                raise ValueError(f"для расхождения {key} нужен разбор в reason")
            consensus[key] = {"label": VALUES[label], "reason": reason}
    if consensus.keys() != first.keys():
        raise ValueError("согласованный набор дней не совпадает с исходным")
    for disagreement in stats["disagreements"]:
        key = disagreement["scenario_id"], disagreement["day"]
        disagreement.update(consensus=consensus[key]["label"], reason=consensus[key]["reason"])
    (ROOT / "p2_human_agreement.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    for split in ("cal", "holdout"):
        with (ROOT / f"{split}_human.jsonl").open("w") as file:
            for key in keys(ROOT / f"{split}_keys.csv"):
                file.write(json.dumps({"scenario_id": key[0], "day": key[1],
                                       "label": consensus[key]["label"]}, ensure_ascii=False) + "\n")
    print(json.dumps({k: stats[k] for k in ("days", "agreement", "cohen_kappa")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
