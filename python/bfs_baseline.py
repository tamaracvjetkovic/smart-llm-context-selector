#!/usr/bin/env python3
"""
bfs_baseline.py - python bfs baseline for context selection.

this script implements the same bfs + exponential-decay scoring pipeline as the
rust engine, but entirely in python using networkx. it serves as:
  - a correctness reference to validate rust results.
  - a performance baseline to measure rust's speedup (typically 10-50x).

pipeline:
  1. load request, graph, and ranges json files
  2. bidirectional bfs to find candidate nodes within max_depth
  3. score candidates using exponential decay: score = 1 / 2^depth
  4. greedily pack top-scored snippets under the line budget
  5. write result json with timings

usage:
  python bfs_baseline.py \
    --request ../experiments/requests/base.json \
    --graph   ../data/java/graph.json \
    --ranges  ../data/java/ranges.json \
    --out     result_python.json
"""

import argparse
import json
import time
from collections import deque

import networkx as nx


def bfs_bidir_depths(G: nx.DiGraph, entry_nodes: list, max_depth: int) -> dict:
    """
    bidirectional bfs: discover nodes within max_depth hops of any entry node,
    following both outgoing (successors) and incoming (predecessors) edges.

    returns a dict mapping each discovered node_id to its minimum bfs depth.

    example:
      graph: A -> B -> C -> D, entry_nodes=["B"], max_depth=1
      result: {"B": 0, "C": 1, "A": 1}
      (D at depth 2 would not be included)
    """
    best_depth = {}
    queue = deque()

    # seed the bfs with entry nodes that exist in the graph.
    for entry in entry_nodes:
        if entry in G:
            best_depth[entry] = 0
            queue.append((entry, 0))

    while queue:
        node, depth = queue.popleft()
        if depth >= max_depth:
            continue

        next_depth = depth + 1

        # outgoing neighbors (callees: "who does this method call?").
        for neighbor in G.successors(node):
            if neighbor not in best_depth:
                best_depth[neighbor] = next_depth
                queue.append((neighbor, next_depth))

        # incoming neighbors (callers: "who calls this method?").
        for neighbor in G.predecessors(node):
            if neighbor not in best_depth:
                best_depth[neighbor] = next_depth
                queue.append((neighbor, next_depth))

    return best_depth


def main():
    parser = argparse.ArgumentParser(
        description="Python BFS baseline for context selection benchmarking."
    )
    parser.add_argument("--request", default="request.json",
                        help="Path to request JSON file")
    parser.add_argument("--graph", required=True,
                        help="Path to graph.json (NetworkX node-link format)")
    parser.add_argument("--ranges", required=True,
                        help="Path to ranges.json (node_id -> file + line range)")
    parser.add_argument("--out", default="result_python.json",
                        help="Path for the output result JSON")
    parser.add_argument("--topk_print", type=int, default=10,
                        help="Number of top-ranked nodes to print (0 = none)")
    args = parser.parse_args()

    t0 = time.perf_counter()

    # load request parameters
    with open(args.request, "r", encoding="utf-8") as f:
        req = json.load(f)

    entry_nodes = req["entry_nodes"]
    max_depth = int(req["max_depth"])
    budget_lines = int(req["budget"]["max"])
    mode = req.get("execution", {}).get("mode", "sequential")
    threads = int(req.get("execution", {}).get("threads", 1))
    run_id = req.get("experiment", {}).get("run_id", "run_python")

    # load graph
    t_load_graph = time.perf_counter()
    with open(args.graph, "r", encoding="utf-8") as f:
        graph_data = json.load(f)
    G = nx.node_link_graph(graph_data, directed=True, multigraph=False, edges="edges")
    load_graph_ms = int((time.perf_counter() - t_load_graph) * 1000)

    # load ranges
    t_load_ranges = time.perf_counter()
    with open(args.ranges, "r", encoding="utf-8") as f:
        ranges = json.load(f)  # dict: node_id -> {"file", "start_line", "end_line"}
    load_ranges_ms = int((time.perf_counter() - t_load_ranges) * 1000)

    node_count = G.number_of_nodes()
    edge_count = G.number_of_edges()

    # bfs: find candidate nodes within max_depth hops
    t_bfs = time.perf_counter()
    best_depth = bfs_bidir_depths(G, entry_nodes, max_depth)
    bfs_ms = int((time.perf_counter() - t_bfs) * 1000)

    # rank: score candidates using exponential decay
    #
    # formula: score = 1 / 2^depth
    # example: depth 0 -> 1.0, depth 1 -> 0.5, depth 2 -> 0.25
    t_rank = time.perf_counter()
    scores = []
    for node_id, depth in best_depth.items():
        score = 1.0 / (2.0 ** depth)
        scores.append((node_id, score, depth))

    # sort: score descending, then depth ascending, then node_id for stability.
    scores.sort(key=lambda x: (-x[1], x[2], x[0]))
    rank_ms = int((time.perf_counter() - t_rank) * 1000)

    # print top-k ranked nodes for quick inspection.
    if args.topk_print > 0:
        print(f"Top {args.topk_print} nodes:")
        for i, (nid, sc, d) in enumerate(scores[: args.topk_print], 1):
            print(f"{i:2d}. depth={d} score={sc:.6f} {nid}")

    # pack: greedily select snippets under line budget
    t_pack = time.perf_counter()
    used = 0
    selected = []

    for node_id, score, depth in scores:
        range_info = ranges.get(node_id)
        if not range_info:
            continue

        start = int(range_info["start_line"])
        end = int(range_info["end_line"])
        lines = max(0, end - start) + 1

        if used + lines > budget_lines:
            continue

        selected.append({
            "node_id": node_id,
            "file": range_info["file"],
            "start_line": start,
            "end_line": end,
            "depth": depth,
            "score": score,
            "lines": lines,
        })

        used += lines
        if used == budget_lines:
            break

    pack_ms = int((time.perf_counter() - t_pack) * 1000)

    # write result json
    total_ms = int((time.perf_counter() - t0) * 1000)

    result = {
        "run_id": run_id,
        "algo": "bfs",
        "mode": mode,
        "threads": threads,
        "entry_nodes": entry_nodes,
        "max_depth": max_depth,
        "node_count": node_count,
        "edge_count": edge_count,
        "bfs_visited": len(best_depth),
        "budget_lines": budget_lines,
        "used_lines": used,
        "timings_ms": {
            "load_graph_ms": load_graph_ms,
            "load_ranges_ms": load_ranges_ms,
            "bfs_ms": bfs_ms,
            "rank_ms": rank_ms,
            "pack_ms": pack_ms,
            "total_ms": total_ms,
        },
        "selected": selected,
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(
        f"OK python bfs visited={len(best_depth)} selected={len(selected)} "
        f"used={used}/{budget_lines} total={total_ms}ms -> {args.out}"
    )


if __name__ == "__main__":
    main()
