"""Train MatchRank and save a versioned artifact.

Usage: python -m matchrank.train [--seed 42]
"""

from __future__ import annotations

import argparse
import json

from .model import save_artifact, train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MatchRank")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    model, report = train_and_evaluate(seed=args.seed)
    path = save_artifact(model)
    print(f"Selected model: {report['selected_model']}")
    print(f"Artifact: {path}")
    print(json.dumps({"test": report["test"], "baseline": report["baseline"]},
                     indent=2))


if __name__ == "__main__":
    main()
