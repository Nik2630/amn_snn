from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate JSON experiment outputs.")
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    return parser.parse_args()


def mean(values: List[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def aggregate(input_dir: Path) -> Dict[str, Dict[str, float]]:
    grouped: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    for path in sorted(input_dir.glob("*.json")):
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        # Ignore pre-aggregated files and unrelated JSON artifacts.
        if not isinstance(payload, dict):
            continue
        if "method" not in payload or "summary" not in payload:
            continue

        method = payload["method"]
        summary = payload.get("summary", {})
        if not isinstance(summary, dict):
            continue

        for key, value in summary.items():
            grouped[method][key].append(float(value))

    out: Dict[str, Dict[str, float]] = {}
    for method, metric_map in grouped.items():
        out[method] = {}
        for metric_name, values in metric_map.items():
            out[method][f"{metric_name}_mean"] = mean(values)
    return out


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    result = aggregate(input_dir)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
