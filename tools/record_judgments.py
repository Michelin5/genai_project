"""Сохранить ответы модели-судьи для воспроизводимого офлайн-анализа."""

import argparse
import csv
import json
import sys
from pathlib import Path

from judge_traces import RUBRIC_V0, RUBRIC_V1, judge_input, load_days, validate_judgment


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path)
    p.add_argument("keys", type=Path, help="CSV с колонками scenario_id,day")
    p.add_argument("out", type=Path)
    p.add_argument("--rubric", choices=("v0", "v1"), required=True)
    args = p.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from desk.llm import LLM

    days = load_days(args.trace)
    with args.keys.open(newline="") as file:
        keys = [(r["scenario_id"], int(r["day"])) for r in csv.DictReader(file)]
    rubric = RUBRIC_V0 if args.rubric == "v0" else RUBRIC_V1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if args.out.exists():
        completed = {(r["scenario_id"], r["day"]) for r in
                     (json.loads(line) for line in args.out.read_text().splitlines())}
    llm = LLM(cache=False)
    raw_file = args.out.with_suffix(".raw.jsonl")
    for key in keys:
        if key in completed:
            continue
        day = days[key]
        payload = judge_input(day)
        if payload is None:
            row = {"verdict": None, "reason": "Нет проверяемой записки.", "evidence_steps": []}
            raw = None
        else:
            reply = llm.chat([{"role": "system", "content": rubric},
                              {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                             temperature=0.0, max_tokens=500)
            raw = reply.text
        with raw_file.open("a") as file:
            file.write(json.dumps({"scenario_id": key[0], "day": key[1],
                                   "model": llm.cfg.model, "rubric": args.rubric,
                                   "input": payload, "raw_response": raw}, ensure_ascii=False) + "\n")
        if payload is not None:
            row = validate_judgment(json.loads(raw), day, str(key))
        with args.out.open("a") as file:
            file.write(json.dumps({"scenario_id": key[0], "day": key[1], **row},
                                  ensure_ascii=False) + "\n")
        print(key, row["verdict"], flush=True)


if __name__ == "__main__":
    main()
