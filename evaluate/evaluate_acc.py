#!/usr/bin/env python
"""Compute success rate from evaluation JSON."""

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute success rate from evaluation JSON")
    parser.add_argument("json_path", type=Path, help="Path to evaluation JSON file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    total = 0
    success = 0
    for group in data.get("records", []):
        for record in group:
            total += 1
            if record.get("goal_reached"):
                success += 1

    success_rate = success / total if total else 0.0
    print(json.dumps({
        "file": str(args.json_path),
        "total": total,
        "success": success,
        "success_rate": success_rate,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
