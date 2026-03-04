#!/usr/bin/env python3
"""
ppr_parallel_baseline.py - python parallel ppr baseline using multiprocessing.

this script mirrors the rust engine's parallel ppr pipeline but uses python's
multiprocessing to parallelize the pagerank inner loop across cpu cores.
it serves as the python parallel baseline for strong and weak scaling experiments.

the parallelization strategy matches the rust engine:
  - bfs candidate discovery is sequential (same as rust)
  - the ppr rank update inner loop is parallelized across worker processes
  - packing and i/o are sequential (same as rust)

usage:
  python ppr_parallel_baseline.py \
    --request ../experiments/requests/base.json \
    --graph   ../data/java/graph.json \
    --ranges  ../data/java/ranges.json \
    --out     result_python_ppr_parallel.json \
    --threads 4
"""

import argparse
import json
import time
from collections import deque
from multiprocessing import shared_memory, Pool

import networkx as nx
import numpy as np


# module-level globals for worker processes.
# workers access shared memory buffers (zero-copy) and read-only adjacency
# lists (copied once at pool init). the rank vector `r` and `dangling` value
# are updated via shared memory between iterations without pool recreation.

_incoming = None      # list of lists: incoming[i] = [j1, j2, ...]
_outdeg = None        # numpy array: out-degree per node
_p = None             # numpy array: personalization vector
_alpha = None         # float: damping factor
_shm_r = None         # shared memory for rank vector
_shm_dang = None      # shared memory for dangling scalar
_n = None             # int: number of nodes


def _init_worker(incoming, outdeg_bytes, p_bytes, alpha, shm_r_name, shm_dang_name, n):
    """initialize shared data in each worker process (called once per pool)."""
    global _incoming, _outdeg, _p, _alpha, _shm_r, _shm_dang, _n
    _incoming = incoming
    _outdeg = np.frombuffer(outdeg_bytes, dtype=np.float64)
    _p = np.frombuffer(p_bytes, dtype=np.float64)
    _alpha = alpha
    _n = n
    _shm_r = shared_memory.SharedMemory(name=shm_r_name, create=False)
    _shm_dang = shared_memory.SharedMemory(name=shm_dang_name, create=False)


def _compute_rank_batch(index_range):
    """compute ppr ranks for a batch of node indices (start, end)."""
    start, end = index_range
    r = np.ndarray((_n,), dtype=np.float64, buffer=_shm_r.buf)
    dangling = np.ndarray((1,), dtype=np.float64, buffer=_shm_dang.buf)[0]

    results = np.empty(end - start, dtype=np.float64)
    for idx, i in enumerate(range(start, end)):
        inbound_sum = 0.0
        for j in _incoming[i]:
            if _outdeg[j] > 0:
                inbound_sum += r[j] / _outdeg[j]
        results[idx] = (1.0 - _alpha) * _p[i] + _alpha * (inbound_sum + dangling * _p[i])
    return start, results


def bfs_bidir_depths(G, entry_nodes, max_depth):
    """
    bidirectional bfs: discover nodes within max_depth hops of any entry node.
    returns a dict mapping node_id -> minimum bfs depth.
    """
    best_depth = {}
    queue = deque()

    for entry in entry_nodes:
        if entry in G:
            best_depth[entry] = 0
            queue.append((entry, 0))

    while queue:
        node, depth = queue.popleft()
        if depth >= max_depth:
            continue
        next_depth = depth + 1

        for neighbor in G.successors(node):
            if neighbor not in best_depth:
                best_depth[neighbor] = next_depth
                queue.append((neighbor, next_depth))

        for neighbor in G.predecessors(node):
            if neighbor not in best_depth:
                best_depth[neighbor] = next_depth
                queue.append((neighbor, next_depth))

    return best_depth


def ppr_parallel(entry_nodes, best_depth, G, alpha, tol, max_iter, num_workers, iter_log=None):
    """
    personalized pagerank with multiprocessing-parallelized inner loop.

    uses shared memory for the rank vector so workers read it directly
    without serialization overhead. the pool is created once and reused
    across all ppr iterations.

    args:
        entry_nodes: list of seed node ids
        best_depth: dict of node_id -> bfs depth
        G: networkx digraph
        alpha: damping factor (0.85 standard)
        tol: convergence tolerance (sum of absolute differences)
        max_iter: maximum iterations
        num_workers: number of parallel worker processes

    returns:
        list of (node_id, score, depth) sorted by score descending
    """
    nodes = sorted(best_depth.keys())
    n = len(nodes)
    if n == 0:
        return []

    idx = {nid: i for i, nid in enumerate(nodes)}

    # build subgraph adjacency (forward + reverse edges among candidates)
    out = [[] for _ in range(n)]
    for i, nid in enumerate(nodes):
        neighbors = set()
        for nei in G.successors(nid):
            if nei in idx:
                neighbors.add(idx[nei])
        for nei in G.predecessors(nid):
            if nei in idx:
                neighbors.add(idx[nei])
        out[i] = sorted(neighbors)

    # build incoming adjacency
    incoming = [[] for _ in range(n)]
    for src, outs in enumerate(out):
        for tgt in outs:
            incoming[tgt].append(src)

    outdeg = np.array([float(len(v)) for v in out], dtype=np.float64)

    # personalization vector
    p = np.zeros(n, dtype=np.float64)
    seeds = [idx[e] for e in entry_nodes if e in idx]
    if not seeds:
        p[:] = 1.0 / n
    else:
        uniform = 1.0 / len(seeds)
        for s in seeds:
            p[s] = uniform

    # shared memory for rank vector and dangling scalar
    r = np.array(p, dtype=np.float64)
    shm_r = shared_memory.SharedMemory(create=True, size=r.nbytes)
    shm_dang = shared_memory.SharedMemory(create=True, size=8)  # 1 float64

    r_shared = np.ndarray(r.shape, dtype=np.float64, buffer=shm_r.buf)
    dang_shared = np.ndarray((1,), dtype=np.float64, buffer=shm_dang.buf)
    np.copyto(r_shared, r)
    dang_shared[0] = 0.0

    # split node indices into chunks for each worker
    chunk_size = max(1, (n + num_workers - 1) // num_workers)
    chunks = [(i, min(i + chunk_size, n)) for i in range(0, n, chunk_size)]

    # create pool once with shared memory references
    pool = Pool(
        processes=num_workers,
        initializer=_init_worker,
        initargs=(incoming, outdeg.tobytes(), p.tobytes(), alpha,
                  shm_r.name, shm_dang.name, n),
    )

    iter_rows = []
    iter_t0 = time.perf_counter()

    try:
        for _it in range(max_iter):
            # compute dangling mass (nodes with no outgoing edges)
            dangling = float(np.sum(r_shared[outdeg == 0]))
            dang_shared[0] = dangling

            # parallel rank update across all nodes (batched)
            results = pool.map(_compute_rank_batch, chunks)

            # gather results into new rank vector
            next_r = np.empty(n, dtype=np.float64)
            for start, batch_results in results:
                next_r[start:start + len(batch_results)] = batch_results

            # convergence check (sum of absolute rank changes)
            diff = float(np.sum(np.abs(next_r - r_shared)))
            np.copyto(r_shared, next_r)

            # record iteration state
            top1 = float(np.max(r_shared))
            elapsed_us = int((time.perf_counter() - iter_t0) * 1_000_000)
            iter_rows.append(f"{_it + 1},{diff:.12e},{top1:.12e},{elapsed_us}")

            if diff < tol:
                break

        # copy final ranks before cleanup
        final_r = np.array(r_shared, copy=True)
    finally:
        pool.close()
        pool.join()
        shm_r.close()
        shm_r.unlink()
        shm_dang.close()
        shm_dang.unlink()

    # write iteration log if requested
    if iter_log:
        with open(iter_log, "w", encoding="utf-8") as f:
            f.write("iteration,abs_diff,top1_score,elapsed_us\n")
            for row in iter_rows:
                f.write(row + "\n")

    # collect results sorted by score descending
    scores = []
    for i, nid in enumerate(nodes):
        depth = best_depth.get(nid, 0)
        scores.append((nid, float(final_r[i]), depth))
    scores.sort(key=lambda x: (-x[1], x[2]))
    return scores


def pack_under_budget(scores, ranges, budget_lines):
    """greedily pack snippets in score order until the line budget is exhausted."""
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
        description="Python parallel PPR baseline for scaling experiments."
    )
    parser.add_argument("--request", required=True,
                        help="Path to request JSON file")
    parser.add_argument("--graph", required=True,
                        help="Path to graph.json")
    parser.add_argument("--ranges", required=True,
                        help="Path to ranges.json")
    parser.add_argument("--out", default="result_python_ppr_parallel.json",
                        help="Output result JSON path")
    parser.add_argument("--threads", type=int, default=1,
                        help="Number of parallel worker processes")
    parser.add_argument("--alpha", type=float, default=0.85)
    parser.add_argument("--tol", type=float, default=1e-9)
    parser.add_argument("--max-iter", type=int, default=50)
    parser.add_argument("--iter-log", default=None,
                        help="Path for iteration convergence CSV")
    args = parser.parse_args()

    t0 = time.perf_counter()

    # load inputs
    with open(args.request, "r", encoding="utf-8") as f:
        req = json.load(f)

    entry_nodes = req["entry_nodes"]
    max_depth = int(req["max_depth"])
    budget_lines = int(req["budget"]["max"])
    run_id = req.get("experiment", {}).get("run_id", "py_ppr_par")

    with open(args.graph, "r", encoding="utf-8") as f:
        graph_data = json.load(f)
    G = nx.node_link_graph(graph_data, directed=True, edges="edges")

    with open(args.ranges, "r", encoding="utf-8") as f:
        ranges = json.load(f)

    # bfs (sequential, same as rust)
    t_bfs = time.perf_counter()
    best_depth = bfs_bidir_depths(G, entry_nodes, max_depth)
    bfs_ms = (time.perf_counter() - t_bfs) * 1000

    # ppr with parallel inner loop
    t_rank = time.perf_counter()
    scores = ppr_parallel(
        entry_nodes, best_depth, G,
        alpha=args.alpha, tol=args.tol, max_iter=args.max_iter,
        num_workers=args.threads,
        iter_log=args.iter_log,
    )
    rank_ms = (time.perf_counter() - t_rank) * 1000

    # pack
    selected, used = pack_under_budget(scores, ranges, budget_lines)

    total_ms = (time.perf_counter() - t0) * 1000

    result = {
        "run_id": run_id,
        "algo": "ppr",
        "mode": "parallel",
        "threads": args.threads,
        "entry_nodes": entry_nodes,
        "max_depth": max_depth,
        "node_count": G.number_of_nodes(),
        "edge_count": G.number_of_edges(),
        "bfs_visited": len(best_depth),
        "budget_lines": budget_lines,
        "used_lines": used,
        "timings_ms": {
            "bfs_ms": round(bfs_ms, 3),
            "rank_ms": round(rank_ms, 3),
            "total_ms": round(total_ms, 3),
        },
        "selected": selected,
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(
        f"OK python ppr parallel threads={args.threads} visited={len(best_depth)} "
        f"selected={len(selected)} used={used}/{budget_lines} "
        f"rank={rank_ms:.1f}ms total={total_ms:.1f}ms -> {args.out}"
    )


if __name__ == "__main__":
    main()
