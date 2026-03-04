#!/usr/bin/env python3
"""
ppr_baseline.py - python baseline for personalized pagerank (ppr) context selection.

this script mirrors the rust engine's ppr pipeline but uses networkx's built-in
pagerank() function. it serves as a correctness reference and performance baseline
for the rust parallel implementation.

pipeline:
  1. load request, graph, and ranges json files
  2. bfs to find candidate nodes within max_depth
  3. build a subgraph of candidates
  4. run personalized pagerank (networkx) on the subgraph
  5. greedily pack top-scored snippets under the line budget
  6. write result json

usage:
  python ppr_baseline.py \
    --request ../experiments/requests/base.json \
    --graph   ../data/java/graph.json \
    --ranges  ../data/java/ranges.json \
    --out     result_python_ppr.json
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
      graph: A -> B -> C, entry_nodes=["B"], max_depth=1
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

        # outgoing neighbors (callees).
        for neighbor in G.successors(node):
            if neighbor not in best_depth:
                best_depth[neighbor] = next_depth
                queue.append((neighbor, next_depth))

        # incoming neighbors (callers).
        for neighbor in G.predecessors(node):
            if neighbor not in best_depth:
                best_depth[neighbor] = next_depth
                queue.append((neighbor, next_depth))

    return best_depth


def pack_under_budget(scores: list, ranges: dict, budget_lines: int) -> tuple:
    """
    greedily pack snippets in score order until the line budget is exhausted.

    args:
        scores: list of (node_id, score, depth), sorted by score descending.
        ranges: dict mapping node_id to {"file", "start_line", "end_line"}.
        budget_lines: maximum total lines allowed.

    returns:
        (selected_list, used_lines) where selected_list contains dicts with
        node_id, file, start_line, end_line, depth, score, lines.

    example:
        budget=50, scores=[("A", 0.9, 0), ("B", 0.5, 1), ("C", 0.2, 2)]
        if A=20 lines, B=25 lines, C=15 lines:
          -> select A (20/50), B (45/50), skip C (45+15=60 > 50)
          -> result: [A, B], used=45
    """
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

    return selected, used


def main():
    parser = argparse.ArgumentParser(
        description="Python PPR baseline for context selection benchmarking."
    )
    parser.add_argument("--request", default="request.json",
                        help="Path to request JSON file")
    parser.add_argument("--graph", required=True,
                        help="Path to graph.json (NetworkX node-link format)")
    parser.add_argument("--ranges", required=True,
                        help="Path to ranges.json (node_id -> file + line range)")
    parser.add_argument("--out", default="result_python_ppr.json",
                        help="Path for the output result JSON")
    parser.add_argument("--iter-log", default=None,
                        help="Path for iteration convergence CSV (iteration,abs_diff,top1_score,elapsed_us)")
    args = parser.parse_args()

    t0 = time.perf_counter()

    # load request parameters
    with open(args.request, "r", encoding="utf-8") as f:
        req = json.load(f)

    entry_nodes = req["entry_nodes"]
    max_depth = int(req["max_depth"])
    budget_lines = int(req["budget"]["max"])
    run_id = req.get("experiment", {}).get("run_id", "py_ppr")

    # load graph and ranges
    with open(args.graph, "r", encoding="utf-8") as f:
        graph_data = json.load(f)
    G = nx.node_link_graph(graph_data, directed=True, edges="edges")

    with open(args.ranges, "r", encoding="utf-8") as f:
        ranges = json.load(f)

    # bfs: find candidate nodes within max_depth hops
    best_depth = bfs_bidir_depths(G, entry_nodes, max_depth)

    # build subgraph of bfs candidates
    candidates = list(best_depth.keys())
    subgraph = G.subgraph(candidates).copy()

    # personalization vector: uniform weight on entry nodes
    #
    # example: entry_nodes=["A", "C"] -> personalization = {"A": 0.5, "C": 0.5}
    # if no entry nodes exist in subgraph, fall back to uniform distribution.
    seeds = [nd for nd in entry_nodes if nd in subgraph]
    if seeds:
        personalization = {nd: 1.0 / len(seeds) for nd in seeds}
    else:
        personalization = {nd: 1.0 / len(subgraph) for nd in subgraph}

    # run ppr with manual power iteration (to log per-iteration state)
    t_rank0 = time.perf_counter()
    alpha = 0.85
    max_ppr_iter = 50
    ppr_tol = 1e-9

    nodes_list = list(subgraph.nodes())
    n = len(nodes_list)
    idx_map = {nid: i for i, nid in enumerate(nodes_list)}

    # build adjacency
    out_neighbors = [[] for _ in range(n)]
    for src, tgt in subgraph.edges():
        if src in idx_map and tgt in idx_map:
            out_neighbors[idx_map[src]].append(idx_map[tgt])
    in_neighbors = [[] for _ in range(n)]
    for i, outs in enumerate(out_neighbors):
        for j in outs:
            in_neighbors[j].append(i)
    outdeg = [len(v) for v in out_neighbors]

    # personalization vector
    p = [0.0] * n
    seed_indices = [idx_map[s] for s in seeds if s in idx_map]
    if seed_indices:
        w = 1.0 / len(seed_indices)
        for si in seed_indices:
            p[si] = w
    else:
        w = 1.0 / n
        p = [w] * n

    r = list(p)
    iter_rows = []
    iter_t0 = time.perf_counter()

    for it in range(1, max_ppr_iter + 1):
        dangling = sum(r[i] for i in range(n) if outdeg[i] == 0)
        next_r = [0.0] * n
        for i in range(n):
            inbound = sum(r[j] / outdeg[j] for j in in_neighbors[i] if outdeg[j] > 0)
            next_r[i] = (1.0 - alpha) * p[i] + alpha * (inbound + dangling * p[i])
        diff = sum(abs(next_r[i] - r[i]) for i in range(n))
        r = next_r
        top1 = max(r)
        elapsed_us = int((time.perf_counter() - iter_t0) * 1_000_000)
        iter_rows.append(f"{it},{diff:.12e},{top1:.12e},{elapsed_us}")
        if diff < ppr_tol:
            break

    pr = {nodes_list[i]: r[i] for i in range(n)}
    rank_ms = int((time.perf_counter() - t_rank0) * 1000)

    # write iteration log if requested
    if args.iter_log:
        with open(args.iter_log, "w", encoding="utf-8") as f:
            f.write("iteration,abs_diff,top1_score,elapsed_us\n")
            for row in iter_rows:
                f.write(row + "\n")

    # sort by ppr score descending, then depth ascending
    scores = sorted(
        ((node_id, score, best_depth[node_id]) for node_id, score in pr.items()),
        key=lambda x: (-x[1], x[2])
    )

    # greedy packing under line budget
    selected, used = pack_under_budget(scores, ranges, budget_lines)

    # write result json
    total_ms = int((time.perf_counter() - t0) * 1000)

    result = {
        "run_id": run_id,
        "algo": "ppr",
        "mode": "python",
        "threads": 1,
        "entry_nodes": entry_nodes,
        "max_depth": max_depth,
        "node_count": G.number_of_nodes(),
        "edge_count": G.number_of_edges(),
        "bfs_visited": len(best_depth),
        "budget_lines": budget_lines,
        "used_lines": used,
        "timings_ms": {
            "rank_ms": rank_ms,
            "total_ms": total_ms,
        },
        "selected": selected,
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(
        f"OK python ppr visited={len(best_depth)} selected={len(selected)} "
        f"used={used}/{budget_lines} total={total_ms}ms -> {args.out}"
    )


if __name__ == "__main__":
    main()
