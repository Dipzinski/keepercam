"""Load the hand-labeled shots and reject rows that would corrupt the evaluation."""

import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

OUTCOMES = {"goal", "catch", "parry", "off_target"}
ACTIONS = {"set", "step", "dive_left", "dive_right", "smother"}
CAMERAS = {"phone-behind", "gopro-behind", "sideline"}


@dataclass(frozen=True)
class Shot:
    """One shot faced. `t_shot_s` is seconds from the start of the session video."""

    session: str
    t_shot_s: float
    outcome: str
    action: str
    camera: str


def parse_shot(row: dict[str, str]) -> Shot:
    """Turn one CSV row into a Shot, or raise ValueError saying what is wrong."""
    if not row["session"]:
        raise ValueError("session is empty")
    try:
        t_shot_s = float(row["t_shot_s"])
    except (TypeError, ValueError):
        t_shot_s = math.nan
    if not (math.isfinite(t_shot_s) and t_shot_s >= 0):
        raise ValueError(f"t_shot_s must be seconds, got {row['t_shot_s']!r}")
    for column, allowed in [
        ("outcome", OUTCOMES),
        ("action", ACTIONS),
        ("camera", CAMERAS),
    ]:
        if row[column] not in allowed:
            raise ValueError(f"{column} {row[column]!r} is not in {sorted(allowed)}")
    return Shot(row["session"], t_shot_s, row["outcome"], row["action"], row["camera"])


def load_shots(path: str | Path) -> list[Shot]:
    """Read every shot in a label file. Errors name the file and line to fix."""
    # utf-8-sig because Excel adds a byte-order mark when it saves a CSV
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = set(Shot.__annotations__) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        shots = []
        for row in reader:
            try:
                shots.append(parse_shot(row))
            except ValueError as e:
                raise ValueError(f"{path} line {reader.line_num}: {e}") from e
        return shots


if __name__ == "__main__":
    try:
        shots = load_shots("eval/events.csv")
    except ValueError as e:
        sys.exit(str(e))
    print(f"{len(shots)} shots from {len({s.session for s in shots})} sessions")
