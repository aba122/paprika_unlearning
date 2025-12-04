#!/usr/bin/env python
"""Compute average conversation length for successful runs."""

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Average conversation turns for successful dialogues")
    parser.add_argument("json_path", type=Path, help="Path to evaluation JSON file")
    parser.add_argument("--turn-key", default="num_turns", help="Key storing number of turns (default: num_turns)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    total_turns = 0
    success_count = 0

    for group in data.get("records", []):
        for record in group:
            if record.get("goal_reached"):
                turns = record.get(args.turn_key)
                if isinstance(turns, (int, float)):
                    total_turns += turns
                    success_count += 1

    avg_turns = total_turns / success_count if success_count else 0.0
    print(json.dumps({
        "file": str(args.json_path),
        "successful_dialogues": success_count,
        "average_turns": avg_turns,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
