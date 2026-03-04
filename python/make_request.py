"""
make_request.py - generate a request json file for the rust context engine.

a request tells the engine which entry nodes to start from, how deep to traverse,
what the line budget is, and whether to run sequentially or in parallel.

usage:
  python make_request.py \
    --entry "org.apache.kafka.clients.Metadata#fetch/0" \
    --max-depth 3 \
    --budget-lines 400 \
    --mode sequential \
    --threads 1 \
    --run-id run_1

  # multiple entry nodes:
  python make_request.py \
    --entry "com.example.A#foo/0" "com.example.B#bar/1" \
    --max-depth 5

  # parallel mode with 8 threads:
  python make_request.py \
    --entry "com.example.A#foo/0" \
    --mode parallel --threads 8 --run-id strong_scaling_t8

output (request.json):
  {
    "entry_nodes": ["org.apache.kafka.clients.Metadata#fetch/0"],
    "max_depth": 3,
    "budget": { "type": "lines", "max": 400 },
    "execution": { "mode": "sequential", "threads": 1 },
    "experiment": { "run_id": "run_1" }
  }
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Generate a request JSON file for the Rust context engine."
    )

    # core context parameters

    parser.add_argument(
        "--entry",
        nargs="+",
        required=True,
        help=(
            'Entry node ID(s) from graph.json. '
            'Format: "package.Class#method/arity". '
            'Example: "org.apache.kafka.clients.Metadata#fetch/0"'
        ),
    )

    parser.add_argument(
        "--max-depth",
        type=int,
        default=3,
        help=(
            "Maximum graph traversal depth (number of hops from entry nodes). "
            "Example: depth=3 means entry -> 1-hop -> 2-hop -> 3-hop neighbors."
        ),
    )

    parser.add_argument(
        "--budget-lines",
        type=int,
        default=400,
        help=(
            "Maximum number of source lines in the final context window. "
            "The engine selects snippets until this limit is reached."
        ),
    )

    # execution / experiment parameters

    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="Number of rayon threads in rust (for scaling experiments). Example: 1, 2, 4, 8.",
    )

    parser.add_argument(
        "--mode",
        choices=["sequential", "parallel"],
        default="sequential",
        help=(
            'Execution mode: "sequential" (single-threaded) or '
            '"parallel" (rayon multi-threaded).'
        ),
    )

    parser.add_argument(
        "--run-id",
        default="run_1",
        help="Identifier for this experiment run (used in csv exports and result tracking).",
    )

    parser.add_argument(
        "--out",
        default=str(
            Path(__file__).parent.parent / "experiments" / "requests" / "request.json"
        ),
        help="Output path for the request JSON file.",
    )

    args = parser.parse_args()

    # build the request object

    request = {
        "entry_nodes": args.entry,
        "max_depth": args.max_depth,
        "budget": {
            "type": "lines",
            "max": args.budget_lines,
        },
        "execution": {
            "mode": args.mode,
            "threads": args.threads,
        },
        "experiment": {
            "run_id": args.run_id,
        },
    }

    # write to file

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(request, indent=2), encoding="utf-8")

    print(f"Wrote request to: {out_path}")


if __name__ == "__main__":
    main()
