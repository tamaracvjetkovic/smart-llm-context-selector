"""
generate_synthetic_graph.py - generate synthetic dependency graphs for benchmarking.

creates large random graphs that mimic the structure of real codebases, along with
dummy source-code ranges. this lets you run scaling experiments without needing a
real java project.

two graph models are available:
  - barabasi-albert (ba): produces scale-free graphs (similar to real call graphs
    where a few "hub" classes are called by many others).
  - erdos-renyi (er): produces uniform random graphs (useful as a control baseline).

output files (written to ../data/synthetic/):
  - {prefix}_graph.json  - networkx node-link json
  - {prefix}_ranges.json - dummy line ranges for each node

usage:
  cd python/
  python generate_synthetic_graph.py

presets (edit main() to customize):
  ba_50k   - barabasi-albert with 50,000 nodes (strong scaling experiments)
  ba_100k  - barabasi-albert with 100,000 nodes (weak scaling experiments)
  er_50k   - erdos-renyi with 50,000 nodes (control/baseline)
"""

import json
import os
import random

import networkx as nx


def make_directed_barabasi_albert(n: int, m: int, seed: int) -> nx.DiGraph:
    """
    generate a directed barabasi-albert graph.

    the ba model produces "scale-free" networks where a few nodes have very high
    degree (hubs), similar to how real codebases have a few heavily-used utility
    classes. since networkx's ba implementation is undirected, we randomly orient
    each edge to make it directed.

    args:
        n:    number of nodes (e.g. 50000).
        m:    number of edges to attach from each new node (e.g. 3).
        seed: random seed for reproducibility.

    returns:
        a directed graph with n nodes and approximately n*m edges.

    example:
      make_directed_barabasi_albert(n=1000, m=3, seed=42)
      -> digraph with ~1000 nodes and ~3000 edges
    """
    rng = random.Random(seed)
    ug = nx.barabasi_albert_graph(n=n, m=m, seed=seed)
    dg = nx.DiGraph()
    dg.add_nodes_from(ug.nodes())
    for u, v in ug.edges():
        if rng.random() < 0.5:
            dg.add_edge(u, v)
        else:
            dg.add_edge(v, u)
    return dg


def make_directed_erdos_renyi(n: int, p: float, seed: int) -> nx.DiGraph:
    """
    generate a directed erdos-renyi random graph.

    each possible edge exists independently with probability p.
    useful as a control baseline where there are no hub nodes.

    args:
        n:    number of nodes.
        p:    edge probability (e.g. 0.00008 for sparse graphs).
        seed: random seed for reproducibility.

    example:
      make_directed_erdos_renyi(n=1000, p=0.01, seed=42)
      -> digraph with ~1000 nodes and ~10,000 edges (n^2 * p)
    """
    return nx.gnp_random_graph(n=n, p=p, seed=seed, directed=True)


def write_outputs(out_dir: str, g: nx.DiGraph, prefix: str):
    """
    write graph and dummy ranges to json files.

    node ids are relabeled to "N0", "N1", ... for readability.
    each node gets a fake 20-line "snippet" distributed across 200 synthetic files.

    args:
        out_dir: directory to write output files.
        g:       the generated graph.
        prefix:  file name prefix (e.g. "ba_50k").

    output:
      {out_dir}/{prefix}_graph.json
      {out_dir}/{prefix}_ranges.json
    """
    os.makedirs(out_dir, exist_ok=True)

    # relabel integer node ids to stable string ids like "N0", "N1", ...
    mapping = {node: f"N{node}" for node in g.nodes()}
    g2 = nx.relabel_nodes(g, mapping, copy=True)

    # write graph.json (networkx node-link format).
    graph_out = os.path.join(out_dir, f"{prefix}_graph.json")
    with open(graph_out, "w", encoding="utf-8") as f:
        json.dump(nx.node_link_data(g2), f, indent=2)

    # write dummy ranges: each node is a fake 20-line "method" in a synthetic file.
    # this is enough for packing experiments and benchmarking.
    ranges = {}
    for node_id in g2.nodes():
        idx = int(node_id[1:])  # strip leading "N"
        fake_file = f"synthetic/File{idx % 200}.java"  # distribute across 200 files
        start = (idx % 400) * 5 + 1
        end = start + 20  # fixed 20-line snippet
        ranges[node_id] = {"file": fake_file, "start_line": start, "end_line": end}

    ranges_out = os.path.join(out_dir, f"{prefix}_ranges.json")
    with open(ranges_out, "w", encoding="utf-8") as f:
        json.dump(ranges, f, indent=2)

    print(f"Saved: {graph_out}")
    print(f"Saved: {ranges_out}")
    print(f"  Nodes: {g2.number_of_nodes()}, Edges: {g2.number_of_edges()}")


def main():
    """
    generate preset synthetic graphs for benchmarking experiments.

    presets:
      ba_50k  - barabasi-albert, 50k nodes  (strong scaling experiments)
      ba_100k - barabasi-albert, 100k nodes  (weak scaling experiments)
      er_50k  - erdos-renyi, 50k nodes       (control baseline)

    to add more sizes, just extend the `presets` list below.
    """
    out_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data",
        "synthetic",
    )

    # (name, model, generation_args)
    presets = [
        ("ba_50k",  "ba", {"n": 50_000,  "m": 3, "seed": 42}),
        ("ba_100k", "ba", {"n": 100_000, "m": 3, "seed": 42}),
        ("er_50k",  "er", {"n": 50_000,  "p": 0.00008, "seed": 42}),
    ]

    for name, kind, args in presets:
        print(f"\nGenerating {name} ({kind})...")
        if kind == "ba":
            g = make_directed_barabasi_albert(**args)
        else:
            g = make_directed_erdos_renyi(**args)
        write_outputs(out_dir=out_dir, g=g, prefix=name)


if __name__ == "__main__":
    main()
