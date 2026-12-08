"""Согласие двух независимых разметчиков; спорные метки оставляет открытыми."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


VALUES = {"true": True, "false": False, "null": None}


def read(path):
    rows = {}
    with Path(path).open(newline="") as file:
        for row in csv.DictReader(file):
            key = (row["scenario_id"], int(row["day"]))
            if key in rows:
                raise ValueError(f"повтор {key} в {path}")
            label = row["label"].strip().lower()
            if label not in VALUES:
                raise ValueError(f"нужна метка true/false/null для {key} в {path}")
            rows[key] = label
    return rows


def agreement(a, b):
    if a.keys() != b.keys():
        raise ValueError("разные наборы дней")
    n = len(a)
    observed = sum(a[k] == b[k] for k in a) / n
    ca, cb = Counter(a.values()), Counter(b.values())
    expected = sum(ca[v] * cb[v] for v in VALUES) / (n * n)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else None
    return {"days": n, "agreement": observed, "expected_agreement": expected,
            "cohen_kappa": kappa,
            "disagreements": [{"scenario_id": k[0], "day": k[1], "first": a[k],
                               "second": b[k]} for k in a if a[k] != b[k]]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--out", type=Path, default=Path("labels/p2_human_agreement.json"))
    args = p.parse_args()
    a, b = read(args.first), read(args.second)
    report = agreement(a, b)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    consensus = args.out.parent / "consensus_template.csv"
    with consensus.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("scenario_id", "day", "label", "reason"))
        for key in a:
            writer.writerow((key[0], key[1], a[key] if a[key] == b[key] else "", ""))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
