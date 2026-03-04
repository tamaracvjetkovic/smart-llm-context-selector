// pipeline overview
//
// load inputs -> build graph (adjacency + reverse) -> bfs candidates -> rank (bfs/ppr) -> pack (budget)
//
// input: request.json, graph.json, ranges.json
// output: result.json
//
// examples (run from the context_engine/ directory):
//
// ```bash
// # bfs ranking (fast, depth-based scoring):
// cargo run --release -- \
//   --request ../experiments/requests/base.json \
//   --graph   ../data/java/graph.json \
//   --ranges  ../data/java/ranges.json \
//   --out     ../result.json \
//   --algo    bfs
//
// # personalized pagerank ranking (more accurate, parallelizable):
// cargo run --release -- \
//   --request ../experiments/requests/base.json \
//   --graph   ../data/java/graph.json \
//   --ranges  ../data/java/ranges.json \
//   --out     ../result.json \
//   --algo    ppr --alpha 0.85 --max-iter 50 --tol 1e-9
// ```

use clap::Parser;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::time::Instant;

// cli arguments
//
// example (run from the context_engine/ directory):
//
// ```bash
// cargo run --release -- \
//   --request ../experiments/requests/base.json \
//   --graph   ../data/java/graph.json \
//   --ranges  ../data/java/ranges.json \
//   --out     ../result.json \
//   --algo    ppr \
//   --alpha   0.85 \
//   --max-iter 50 \
//   --tol     1e-9
// ```
#[derive(Parser, Debug)]
#[command(author, version, about = "Graph-based smart context selector for LLMs")]
struct Args {
    /// path to request.json (defines entry nodes, depth, budget, execution mode)
    #[arg(long, default_value = "request.json")]
    request: String,

    /// path to graph.json (networkx node-link json format)
    #[arg(long)]
    graph: String,

    /// path to ranges.json (maps node ids to file + line ranges)
    #[arg(long)]
    ranges: String,

    /// path for the output result.json
    #[arg(long, default_value = "result.json")]
    out: String,

    /// ranking algorithm: "bfs" (fast, depth-based) or "ppr" (personalized pagerank)
    #[arg(long, default_value = "bfs")]
    algo: String,

    /// ppr damping factor (alpha). higher = more weight on link structure.
    /// typical value: 0.85
    #[arg(long, default_value_t = 0.85)]
    alpha: f64,

    /// ppr convergence tolerance (sum of absolute differences). smaller = more precise but slower.
    #[arg(long, default_value_t = 1e-9)]
    tol: f64,

    /// ppr maximum iterations before stopping.
    #[arg(long, default_value_t = 50)]
    max_iter: usize,

    /// optional path for the iteration log csv.
    /// when provided, the ppr loop writes one row per iteration with columns:
    ///   iteration, abs_diff, top1_score, elapsed_us
    /// this file is used by the rust visualizer (bin/visualize) to plot convergence.
    #[arg(long)]
    iter_log: Option<String>,
}

// input json models

/// a request that configures one run of the context engine.
///
/// json example:
///
/// ```json
/// {
///   "entry_nodes": ["org.apache.kafka.clients.Metadata#fetch/0"],
///   "max_depth": 3,
///   "budget": { "type": "lines", "max": 400 },
///   "execution": { "mode": "parallel", "threads": 4 },
///   "experiment": { "run_id": "strong_scaling_t4" }
/// }
/// ```
#[derive(Deserialize, Debug)]
struct Request {
    /// starting nodes in the graph (e.g. the method the developer is editing).
    entry_nodes: Vec<String>,

    /// how many hops (edges) to follow from entry nodes during bfs.
    /// example: max_depth=3 means entry -> 1-hop -> 2-hop -> 3-hop neighbors.
    max_depth: usize,

    /// line budget for the final context window.
    budget: Budget,

    /// controls sequential vs. parallel execution and thread count.
    execution: Execution,

    /// metadata for experiment tracking (run id, labels, etc.).
    experiment: Experiment,
}

/// line budget for the context window.
///
/// example:
///
/// ```json
/// { "type": "lines", "max": 400 }
/// ```
///
/// this means: select code snippets until their total line count reaches 400.
#[derive(Deserialize, Debug)]
struct Budget {
    /// budget type (currently only "lines" is supported).
    #[serde(rename = "type")]
    budget_type: String,

    /// maximum number of lines allowed in the final context.
    max: usize,
}

/// execution configuration for the rust engine.
///
/// examples:
///
/// sequential (single-threaded):
/// ```json
/// { "mode": "sequential", "threads": 1 }
/// ```
///
/// parallel (4 threads via rayon):
/// ```json
/// { "mode": "parallel", "threads": 4 }
/// ```
#[derive(Deserialize, Debug)]
struct Execution {
    /// "sequential" or "parallel"
    mode: String,

    /// number of rayon threads (only used when mode = "parallel").
    threads: usize,
}

/// experiment metadata used for tracking and csv export.
#[derive(Deserialize, Debug)]
struct Experiment {
    /// unique identifier for this experiment run (e.g. "strong_scaling_t4").
    run_id: String,
}

/// networkx node-link json format for the dependency graph.
///
/// this is what `nx.node_link_data(G)` produces in python.
/// the graph file contains a list of nodes and a list of directed edges.
///
/// json example:
///
/// ```json
/// {
///   "nodes": [{"id": "A"}, {"id": "B"}, {"id": "C"}],
///   "edges": [{"source": "A", "target": "B"}, {"source": "B", "target": "C"}]
/// }
/// ```
#[derive(Deserialize, Debug)]
struct NodeLinkGraph {
    nodes: Vec<NodeRecord>,

    /// directed edges. accepts both "links" and "edges" keys from json.
    #[serde(alias = "edges")]
    links: Vec<LinkRecord>,
}

/// a single node in the graph (just an id string).
///
/// node ids follow the format: `package.Class#method/arity`
/// example: `"org.apache.kafka.clients.Metadata#fetch/0"`
#[derive(Deserialize, Debug)]
struct NodeRecord {
    id: String,
}

/// a single directed edge: source -> target.
///
/// example: `{ "source": "A#foo/1", "target": "B#bar/2" }`
/// means function `A#foo/1` calls function `B#bar/2`.
#[derive(Deserialize, Debug)]
struct LinkRecord {
    source: String,
    target: String,
}

/// maps a node id to its location in the source code.
///
/// json example (inside ranges.json):
///
/// ```json
/// {
///   "org.apache.kafka.clients.Metadata#fetch/0": {
///     "file": "clients/src/main/java/org/apache/kafka/clients/Metadata.java",
///     "start_line": 120,
///     "end_line": 145
///   }
/// }
/// ```
#[derive(Deserialize, Debug, Clone)]
struct RangeInfo {
    /// relative file path from the project root.
    file: String,

    /// first line of the method/function in the source file.
    start_line: usize,

    /// last line of the method/function in the source file.
    end_line: usize,
}

// output json models

/// one code snippet selected for the llm context window.
///
/// json example:
///
/// ```json
/// {
///   "node_id": "org.apache.kafka.clients.Metadata#fetch/0",
///   "file": "clients/src/main/java/.../Metadata.java",
///   "start_line": 120,
///   "end_line": 145,
///   "depth": 1,
///   "score": 0.5,
///   "lines": 26
/// }
/// ```
#[derive(Serialize)]
struct SelectedSnippet {
    node_id: String,
    file: String,
    start_line: usize,
    end_line: usize,
    /// bfs depth from the nearest entry node (0 = entry node itself).
    depth: usize,
    /// ranking score (higher = more relevant). depends on the algorithm used.
    score: f64,
    /// number of source lines in this snippet (end_line - start_line + 1).
    lines: usize,
}

/// timing breakdown for each pipeline stage (in microseconds).
///
/// useful for benchmarking and identifying bottlenecks.
#[derive(Serialize)]
struct TimingsUs {
    /// time to read and parse all json input files.
    load_us: u128,
    /// time to build the in-memory graph (adjacency + reverse adjacency).
    build_us: u128,
    /// time for the bfs candidate discovery phase.
    bfs_us: u128,
    /// time for the ranking phase (bfs scoring or ppr iterations).
    rank_us: u128,
    /// time for the greedy packing phase (budget knapsack).
    pack_us: u128,
    /// total wall-clock time for the entire pipeline.
    total_us: u128,
}

/// the complete output written to result.json.
///
/// contains run metadata, graph statistics, timing breakdown,
/// and the list of selected code snippets.
#[derive(Serialize)]
struct ResultJson {
    run_id: String,
    algo: String,
    mode: String,
    threads: usize,

    entry_nodes: Vec<String>,
    max_depth: usize,

    node_count: usize,
    edge_count: usize,
    bfs_visited: usize,

    budget_lines: usize,
    used_lines: usize,

    timings_us: TimingsUs,
    selected: Vec<SelectedSnippet>,
}

// internal graph representation

/// in-memory directed graph with both forward and reverse adjacency lists.
///
/// we store both directions so bfs can traverse outgoing and incoming edges,
/// which is important for finding all related code (callers + callees).
///
/// example:
///
/// given edges: A -> B, A -> C, B -> C
///
/// ```text
/// forward adjacency (adj):     reverse adjacency (rev):
///   A -> [B, C]                   A -> []
///   B -> [C]                      B -> [A]
///   C -> []                       C -> [A, B]
/// ```
struct Graph {
    /// forward adjacency: node -> list of outgoing neighbors.
    adj: HashMap<String, Vec<String>>,

    /// reverse adjacency: node -> list of incoming neighbors.
    rev: HashMap<String, Vec<String>>,

    /// total number of directed edges.
    edge_count: usize,
}

impl Graph {
    /// build the graph from a networkx node-link json structure.
    ///
    /// steps:
    /// 1. register all node ids (even isolated nodes with no edges).
    /// 2. add forward edges: source -> target.
    /// 3. build reverse edges: target -> source (for bidirectional bfs).
    fn from_node_link(nl: NodeLinkGraph) -> Self {
        let mut adj: HashMap<String, Vec<String>> = HashMap::new();

        // ensure every node exists in the adjacency map (even if it has no edges).
        for n in &nl.nodes {
            adj.entry(n.id.clone()).or_default();
        }

        // add directed forward edges (source -> target).
        for e in &nl.links {
            adj.entry(e.source.clone())
                .or_default()
                .push(e.target.clone());
        }

        // build the reverse adjacency (target -> source).
        let mut rev: HashMap<String, Vec<String>> = HashMap::new();
        for node_id in adj.keys() {
            rev.entry(node_id.clone()).or_default();
        }
        for (src, targets) in &adj {
            for tgt in targets {
                rev.entry(tgt.clone()).or_default().push(src.clone());
            }
        }

        let edge_count = adj.values().map(|v| v.len()).sum();

        Self { adj, rev, edge_count }
    }

    /// returns the total number of nodes in the graph.
    fn node_count(&self) -> usize {
        self.adj.len()
    }
}

// step 1: bfs candidate discovery

/// discover candidate nodes within `max_depth` hops of the entry nodes
/// using bidirectional bfs (follows both outgoing and incoming edges).
///
/// returns:
///
/// - `best_depth`: maps each discovered node to its minimum bfs depth from any entry node.
/// - `visited_count`: total number of nodes discovered.
///
/// example:
///
/// given graph: A -> B -> C -> D, with entry_nodes = ["B"] and max_depth = 1:
///
/// ```text
/// discovered:
///   B (depth 0)  <- entry node
///   C (depth 1)  <- outgoing neighbor of B
///   A (depth 1)  <- incoming neighbor of B (via reverse adjacency)
///
/// D is not discovered (it would need depth 2).
/// ```
fn bfs_candidates(
    entry_nodes: &[String],
    max_depth: usize,
    g: &Graph,
) -> (HashMap<String, usize>, usize) {
    let mut visited: HashSet<String> = HashSet::new();
    let mut best_depth: HashMap<String, usize> = HashMap::new();
    let mut queue: VecDeque<(String, usize)> = VecDeque::new();

    // seed the bfs queue with entry nodes that actually exist in the graph.
    for entry in entry_nodes {
        if g.adj.contains_key(entry) {
            visited.insert(entry.clone());
            best_depth.insert(entry.clone(), 0);
            queue.push_back((entry.clone(), 0));
        }
    }

    // standard bfs loop: pop a node, explore its forward + reverse neighbors.
    while let Some((node, depth)) = queue.pop_front() {
        if depth >= max_depth {
            continue; // don't explore beyond the depth limit
        }
        let next_depth = depth + 1;

        // explore outgoing neighbors (callees: "who does this node call?").
        if let Some(neighbors) = g.adj.get(&node) {
            for neighbor in neighbors {
                if visited.insert(neighbor.clone()) {
                    best_depth.insert(neighbor.clone(), next_depth);
                    queue.push_back((neighbor.clone(), next_depth));
                }
            }
        }

        // explore incoming neighbors (callers: "who calls this node?").
        if let Some(neighbors) = g.rev.get(&node) {
            for neighbor in neighbors {
                if visited.insert(neighbor.clone()) {
                    best_depth.insert(neighbor.clone(), next_depth);
                    queue.push_back((neighbor.clone(), next_depth));
                }
            }
        }
    }

    (best_depth, visited.len())
}

// step 2: scoring / ranking

/// score nodes using a simple exponential decay based on bfs depth.
///
/// formula: `score = 1 / 2^depth`
///
/// example:
///
/// ```text
/// depth 0 -> score = 1.000  (entry node itself)
/// depth 1 -> score = 0.500  (direct neighbor)
/// depth 2 -> score = 0.250  (2 hops away)
/// depth 3 -> score = 0.125  (3 hops away)
/// ```
///
/// returns a list of `(node_id, score, depth)` sorted by score descending.
fn score_bfs(best_depth: &HashMap<String, usize>) -> Vec<(String, f64, usize)> {
    let mut scores: Vec<(String, f64, usize)> = best_depth
        .iter()
        .map(|(id, &depth)| {
            let score = 1.0 / (2.0_f64.powi(depth as i32));
            (id.clone(), score, depth)
        })
        .collect();

    // primary sort: score descending. tie-break: depth ascending, then node id.
    scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.2.cmp(&b.2)));
    scores
}

/// score nodes using personalized pagerank (ppr) on the bfs-induced subgraph.
///
/// ppr is a graph centrality algorithm that finds important nodes relative to
/// a set of "seed" nodes (the entry points). it works by simulating a random
/// walk that either follows edges or teleports back to a seed node.
///
/// how it works:
///
/// 1. restrict the graph to only the bfs candidate nodes (the subgraph).
/// 2. set the personalization vector: uniform weight on entry nodes, 0 elsewhere.
/// 3. iterate the pagerank update rule until convergence (sum of absolute differences < `tol`):
///
///    ```text
///    r_new[i] = (1 - alpha) * p[i]  +  alpha * (sum(r[j]/outdeg[j]) + dangling * p[i])
///                teleport part          link-following part (including dangling nodes)
///    ```
///
/// 4. when `parallel=true`, the inner loop over all nodes runs via rayon.
///
/// parameters:
///
/// - `alpha`: damping factor (0.85 = 85% chance of following a link, 15% teleport).
/// - `tol`: stop iterating when the sum of absolute rank changes drops below this threshold.
/// - `max_iter`: hard cap on the number of iterations.
/// - `parallel`: if true, uses rayon's `par_iter_mut` for the rank update step.
///
/// returns a list of `(node_id, score, depth)` sorted by ppr score descending.
fn score_ppr(
    entry_nodes: &[String],
    best_depth: &HashMap<String, usize>,
    g: &Graph,
    alpha: f64,
    tol: f64,
    max_iter: usize,
    parallel: bool,
    iter_log: &Option<String>,
) -> Vec<(String, f64, usize)> {
    // sort node ids for deterministic, reproducible results across runs.
    let mut nodes: Vec<String> = best_depth.keys().cloned().collect();
    nodes.sort();

    let n = nodes.len();
    if n == 0 {
        return vec![];
    }

    // create a fast lookup: node_id -> index in the [0..n) array.
    let mut idx: HashMap<String, usize> = HashMap::with_capacity(n);
    for (i, id) in nodes.iter().enumerate() {
        idx.insert(id.clone(), i);
    }

    // build the outgoing adjacency list restricted to the candidate subgraph.
    // both forward and reverse edges are included (undirected view for ppr).
    //
    // example: if candidates are {A, B, C} and edges are A->B, B->C, D->A:
    //   - A->B is included (both A and B are candidates)
    //   - B->C is included
    //   - D->A is excluded (D is not a candidate)
    let mut out: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, id) in nodes.iter().enumerate() {
        let mut neighbors = HashSet::new();

        // forward edges (outgoing calls).
        if let Some(neis) = g.adj.get(id) {
            for nei in neis {
                if let Some(&j) = idx.get(nei) {
                    neighbors.insert(j);
                }
            }
        }

        // reverse edges (incoming calls) - included for better ranking.
        if let Some(neis) = g.rev.get(id) {
            for nei in neis {
                if let Some(&j) = idx.get(nei) {
                    neighbors.insert(j);
                }
            }
        }

        let mut v: Vec<usize> = neighbors.into_iter().collect();
        v.sort_unstable();
        out[i] = v;
    }

    // build incoming adjacency for fast "sum over inbound neighbors" in ppr.
    // if out[src] contains tgt, then incoming[tgt] contains src.
    let mut incoming: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (src, outs) in out.iter().enumerate() {
        for &tgt in outs {
            incoming[tgt].push(src);
        }
    }

    // precompute out-degrees for the rank update formula.
    let outdeg: Vec<usize> = out.iter().map(|v| v.len()).collect();

    // personalization vector `p`: tells ppr where to "teleport" back to.
    //
    // example: entry_nodes = ["A", "C"], both in candidates.
    //   p = [0.5, 0.0, 0.5, 0.0, ...]  (uniform weight on seeds only)
    //
    // if no entry nodes exist in the candidate set, fall back to uniform.
    let mut p = vec![0.0_f64; n];
    let seeds: Vec<usize> = entry_nodes
        .iter()
        .filter_map(|e| idx.get(e).copied())
        .collect();

    if seeds.is_empty() {
        let uniform = 1.0 / (n as f64);
        p.fill(uniform);
    } else {
        let uniform = 1.0 / (seeds.len() as f64);
        for i in seeds {
            p[i] = uniform;
        }
    }

    // initialize the rank vector r = p (standard starting point for ppr).
    let mut r = p.clone();
    let mut next = vec![0.0_f64; n];

    // iteration log: records (iteration, abs_diff, top1_score, elapsed_us) per step.
    let mut iter_rows: Vec<String> = Vec::new();
    let iter_start = Instant::now();

    // power iteration loop: repeatedly update ranks until convergence.
    for _iter in 0..max_iter {
        // dangling mass: sum of ranks for nodes with no outgoing edges.
        // these nodes' rank must be redistributed according to the personalization vector.
        let mut dangling = 0.0_f64;
        for (i, &deg) in outdeg.iter().enumerate() {
            if deg == 0 {
                dangling += r[i];
            }
        }

        // compute the new rank for a single node i.
        // this closure is used by both sequential and parallel paths.
        let compute_rank_for_node = |i: usize| -> f64 {
            // sum contributions from all nodes that link to node i.
            let inbound_sum: f64 = incoming[i]
                .iter()
                .filter(|&&j| outdeg[j] > 0)
                .map(|&j| r[j] / (outdeg[j] as f64))
                .sum();

            // ppr update rule:
            //   (1-alpha) * p[i]           -> teleport probability
            //   alpha * inbound_sum        -> link-following probability
            //   alpha * dangling * p[i]    -> redistribute dangling node mass
            (1.0 - alpha) * p[i] + alpha * (inbound_sum + dangling * p[i])
        };

        // apply the update to all nodes - either in parallel or sequentially.
        if parallel {
            next.par_iter_mut()
                .enumerate()
                .for_each(|(i, v)| *v = compute_rank_for_node(i));
        } else {
            for i in 0..n {
                next[i] = compute_rank_for_node(i);
            }
        }

        // convergence check: if sum of absolute rank changes < tolerance, we're done.
        let diff: f64 = (0..n).map(|i| (next[i] - r[i]).abs()).sum();

        std::mem::swap(&mut r, &mut next);

        // record iteration state for the convergence log.
        let top1 = r.iter().cloned().fold(0.0_f64, f64::max);
        let elapsed = iter_start.elapsed().as_micros();
        iter_rows.push(format!("{},{:.12e},{:.12e},{}", _iter + 1, diff, top1, elapsed));

        if diff < tol {
            break;
        }
    }

    // write iteration log csv if a path was provided.
    if let Some(path) = iter_log {
        let mut csv = String::from("iteration,abs_diff,top1_score,elapsed_us\n");
        for row in &iter_rows {
            csv.push_str(row);
            csv.push('\n');
        }
        fs::write(path, csv).ok();
    }

    // collect results as (node_id, ppr_score, bfs_depth), sorted by score descending.
    let mut scores: Vec<(String, f64, usize)> = nodes
        .into_iter()
        .enumerate()
        .map(|(i, id)| {
            let depth = *best_depth.get(&id).unwrap_or(&usize::MAX);
            (id, r[i], depth)
        })
        .collect();

    scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.2.cmp(&b.2)));
    scores
}

// step 3: greedy packing under line budget

/// pack the highest-scored nodes into the context window without exceeding the budget.
///
/// this uses a greedy strategy: iterate through nodes in score order and include
/// each one if its snippet fits within the remaining line budget. snippets that
/// don't fit are skipped (not a full knapsack optimization - greedy is sufficient
/// because snippets are similarly sized and we want the highest-scored ones first).
///
/// example:
///
/// ```text
/// budget: 100 lines
///
/// rank  node   lines  score   action
///  1    A       30    1.000   include (used: 30/100)
///  2    B       25    0.500   include (used: 55/100)
///  3    C       60    0.250   skip (55+60=115 > 100)
///  4    D       40    0.125   include (used: 95/100)
///  5    E       10    0.063   skip (95+10=105 > 100)
///
/// result: [A, B, D] with 95 lines used out of 100.
/// ```
///
/// returns:
///
/// - `selected`: list of `SelectedSnippet` structs in score order.
/// - `used_lines`: total number of lines consumed.
fn pack_under_budget(
    scores: &[(String, f64, usize)],
    ranges: &HashMap<String, RangeInfo>,
    budget_lines: usize,
) -> (Vec<SelectedSnippet>, usize) {
    let mut used_lines: usize = 0;
    let mut selected: Vec<SelectedSnippet> = Vec::new();

    for (id, score, depth) in scores {
        // skip nodes that don't have a corresponding source code range.
        let range = match ranges.get(id) {
            Some(r) => r,
            None => continue,
        };

        let lines = range.end_line.saturating_sub(range.start_line) + 1;

        // skip if adding this snippet would exceed the budget.
        if used_lines + lines > budget_lines {
            continue;
        }

        selected.push(SelectedSnippet {
            node_id: id.clone(),
            file: range.file.clone(),
            start_line: range.start_line,
            end_line: range.end_line,
            depth: *depth,
            score: *score,
            lines,
        });

        used_lines += lines;
        if used_lines == budget_lines {
            break; // budget exactly filled
        }
    }

    (selected, used_lines)
}

// i/o helpers

/// read a json file and deserialize it into type T.
fn read_json<T: for<'de> Deserialize<'de>>(path: &str) -> Result<T, Box<dyn std::error::Error>> {
    let text = fs::read_to_string(path)?;
    Ok(serde_json::from_str(&text)?)
}

/// serialize a value to pretty-printed json and write it to a file.
fn write_json_pretty<T: Serialize>(
    path: &str,
    value: &T,
) -> Result<(), Box<dyn std::error::Error>> {
    fs::write(path, serde_json::to_string_pretty(value)?)?;
    Ok(())
}

// main: pipeline orchestration

/// the main pipeline glues all stages together:
///
/// 1. load - read request.json, graph.json, ranges.json
/// 2. build - construct the in-memory graph (forward + reverse adjacency)
/// 3. bfs - discover candidate nodes within max_depth hops
/// 4. rank - score candidates using bfs scoring or personalized pagerank
/// 5. pack - greedily select top-scored snippets under the line budget
/// 6. write - output result.json with selected snippets + timing data
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let t_total = Instant::now();
    let args = Args::parse();

    // stage 1: load all input files
    let t_load = Instant::now();
    let request: Request = read_json(&args.request)?;
    let nl_graph: NodeLinkGraph = read_json(&args.graph)?;
    let ranges: HashMap<String, RangeInfo> = read_json(&args.ranges)?;
    let load_us = t_load.elapsed().as_micros();

    // configure rayon thread pool (if parallel mode requested).
    // note: build_global() can only be called once per process.
    // we silently ignore errors (e.g. if called again in tests).
    if request.execution.mode == "parallel" && request.execution.threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(request.execution.threads)
            .build_global();
    }

    // stage 2: build the in-memory graph
    let t_build = Instant::now();
    let g = Graph::from_node_link(nl_graph);
    let build_us = t_build.elapsed().as_micros();

    // stage 3: bfs candidate discovery
    let t_bfs = Instant::now();
    let (best_depth, bfs_visited) =
        bfs_candidates(&request.entry_nodes, request.max_depth, &g);
    let bfs_us = t_bfs.elapsed().as_micros();

    // stage 4: rank candidates
    let t_rank = Instant::now();
    let algo = args.algo.to_lowercase();
    let parallel_rank = request.execution.mode == "parallel" && request.execution.threads > 1;

    let scores: Vec<(String, f64, usize)> = match algo.as_str() {
        "bfs" => score_bfs(&best_depth),
        "ppr" => score_ppr(
            &request.entry_nodes,
            &best_depth,
            &g,
            args.alpha,
            args.tol,
            args.max_iter,
            parallel_rank,
            &args.iter_log,
        ),
        other => {
            return Err(format!("Unknown --algo '{}'. Use 'bfs' or 'ppr'.", other).into())
        }
    };
    let rank_us = t_rank.elapsed().as_micros();

    // stage 5: greedy packing under line budget
    let t_pack = Instant::now();
    let budget_lines = request.budget.max;
    let (selected, used_lines) = pack_under_budget(&scores, &ranges, budget_lines);
    let pack_us = t_pack.elapsed().as_micros();

    // stage 6: write result.json
    let total_us = t_total.elapsed().as_micros();

    let result = ResultJson {
        run_id: request.experiment.run_id.clone(),
        algo: algo.clone(),
        mode: request.execution.mode.clone(),
        threads: request.execution.threads,

        entry_nodes: request.entry_nodes.clone(),
        max_depth: request.max_depth,

        node_count: g.node_count(),
        edge_count: g.edge_count,
        bfs_visited,

        budget_lines,
        used_lines,

        timings_us: TimingsUs {
            load_us,
            build_us,
            bfs_us,
            rank_us,
            pack_us,
            total_us,
        },
        selected,
    };

    write_json_pretty(&args.out, &result)?;

    // print a one-line summary to stdout for quick verification.
    println!(
        "ok algo={} mode={} threads={} visited={} selected={} used={}/{} total={}ms -> {}",
        result.algo,
        result.mode,
        result.threads,
        result.bfs_visited,
        result.selected.len(),
        result.used_lines,
        result.budget_lines,
        result.timings_us.total_us / 1000,
        args.out
    );

    Ok(())
}
