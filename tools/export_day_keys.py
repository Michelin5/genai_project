"""Сформировать список дней трассы для записи оценок судьи."""

import csv
import sys
from pathlib import Path

from judge_traces import load_days


def main():
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    with target.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("scenario_id", "day"))
        writer.writerows(load_days(source))


if __name__ == "__main__":
    main()
