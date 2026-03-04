#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════════════════════
#  run_all.sh - Single script that runs everything needed for the project report.
#
#  What it does (in order):
#    PHASE 1: Build Rust binaries (context_engine + visualize)
#    PHASE 2: Strong scaling experiments (30 runs x 5 thread counts x Rust+Python)
#    PHASE 3: Weak scaling experiments (30 runs x 4 configs x Rust+Python)
#    PHASE 4: Iteration convergence logs (Rust + Python, for Plotters visualization)
#    PHASE 5: Generate all plots (Python scaling plots + Rust convergence plots)
#
#  Final outputs (everything needed for the report):
#    experiments/scaling_results.csv  - all scaling data (540 rows, 30 runs x 18 configs)
#    experiments/iter_logs/           - per-iteration convergence CSVs (4 files)
#    experiments/plots/               - all PNG charts (5 scaling + 3 convergence)
#
#  Usage:
#    cd experiments/
#    bash run_all.sh
#
#  Prerequisites:
#    - Rust toolchain (cargo) installed
#    - Python venv at ../python.venv/ with dependencies from requirements.txt
#    - Input data at ../data/java/graph.json and ../data/java/ranges.json
#    - Base request at experiments/requests/base.json
# ═══════════════════════════════════════════════════════════════════════════════
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

BIN="$PROJECT_ROOT/context_engine/target/release/context_engine"
VIS="$PROJECT_ROOT/context_engine/target/release/visualize"
PY="$PROJECT_ROOT/python.venv/bin/python3"
PYDIR="$PROJECT_ROOT/python"

GRAPH="$PROJECT_ROOT/data/java/graph.json"
RANGES="$PROJECT_ROOT/data/java/ranges.json"
REQ="$SCRIPT_DIR/requests/base.json"

TMPDIR="$SCRIPT_DIR/.tmp"         # temporary raw JSONs (cleaned up at the end)
ITERDIR="$SCRIPT_DIR/iter_logs"
PLOTDIR="$SCRIPT_DIR/plots"
SCALING_CSV="$SCRIPT_DIR/scaling_results.csv"

RUNS=30
THREADS=(1 2 4 8 12)
STRONG_DEPTH=12
MAX_ITER=200

mkdir -p "$TMPDIR" "$ITERDIR" "$PLOTDIR"

# Helper: generate a request JSON with given depth, mode, threads
gen_request() {
    local depth=$1 mode=$2 threads=$3 outfile=$4
    "$PY" -c "
import json, sys
r = json.load(open(sys.argv[1]))
r['max_depth'] = int(sys.argv[2])
r['execution']['mode'] = sys.argv[3]
r['execution']['threads'] = int(sys.argv[4])
json.dump(r, open(sys.argv[5], 'w'), indent=2)
" "$REQ" "$depth" "$mode" "$threads" "$outfile"
}

# Helper: extract timing row from Rust result JSON
extract_rust() {
    local experiment=$1 threads=$2 depth=$3 run_num=$4 result_file=$5
    "$PY" -c "
import json, sys
r = json.load(open(sys.argv[1]))
total = r['timings_us']['total_us'] / 1000.0
rank = r['timings_us']['rank_us'] / 1000.0
bfs = r['timings_us']['bfs_us'] / 1000.0
visited = r['bfs_visited']
print(f'${experiment},rust,${threads},${depth},{visited},${run_num},{total:.3f},{rank:.3f},{bfs:.3f}')
" "$result_file"
}

# Helper: extract timing row from Python result JSON
extract_python() {
    local experiment=$1 threads=$2 depth=$3 run_num=$4 result_file=$5
    "$PY" -c "
import json, sys
r = json.load(open(sys.argv[1]))
total = r['timings_ms']['total_ms']
rank = r['timings_ms']['rank_ms']
bfs = r['timings_ms'].get('bfs_ms', 0)
visited = r['bfs_visited']
print(f'${experiment},python,${threads},${depth},{visited},${run_num},{total:.3f},{rank:.3f},{bfs:.3f}')
" "$result_file"
}

# ═══════════════════════════════════════════════════════════════════════════════
#  PHASE 1: Build Rust release binaries
# ═══════════════════════════════════════════════════════════════════════════════
echo ""
echo "═══ PHASE 1: Building Rust release binaries ═══"
cd "$PROJECT_ROOT/context_engine"
cargo build --release
cd "$SCRIPT_DIR"
echo "Built: $BIN"
echo "Built: $VIS"

# ═══════════════════════════════════════════════════════════════════════════════
#  PHASE 2: Strong Scaling (Amdahl's Law) - 30 runs per config
#
#  Fixed graph (depth=12, ~9400 nodes), vary thread count: 1, 2, 4, 8, 12
#  Both Rust and Python parallel implementations.
# ═══════════════════════════════════════════════════════════════════════════════
echo ""
echo "═══ PHASE 2: Strong scaling ($RUNS runs per config) ═══"

echo "experiment,language,threads,depth,bfs_visited,run_number,total_ms,rank_ms,bfs_ms" > "$SCALING_CSV"

echo "--- Strong Scaling: Rust ---"
for t in "${THREADS[@]}"; do
    REQ_FILE="$TMPDIR/req_strong_rust_t${t}.json"
    gen_request $STRONG_DEPTH "parallel" $t "$REQ_FILE"
    echo -n "  threads=$t: "
    for run in $(seq 1 $RUNS); do
        OUT_FILE="$TMPDIR/strong_rust_t${t}_r${run}.json"
        "$BIN" --request "$REQ_FILE" --graph "$GRAPH" --ranges "$RANGES" \
               --out "$OUT_FILE" --algo ppr --max-iter $MAX_ITER 2>/dev/null
        ROW=$(extract_rust "strong" "$t" "$STRONG_DEPTH" "$run" "$OUT_FILE")
        echo "$ROW" >> "$SCALING_CSV"
    done
    echo "done"
done

echo "--- Strong Scaling: Python ---"
for t in "${THREADS[@]}"; do
    REQ_FILE="$TMPDIR/req_strong_py_t${t}.json"
    gen_request $STRONG_DEPTH "parallel" $t "$REQ_FILE"
    echo -n "  threads=$t: "
    for run in $(seq 1 $RUNS); do
        OUT_FILE="$TMPDIR/strong_python_t${t}_r${run}.json"
        "$PY" "$PYDIR/ppr_parallel_baseline.py" \
            --request "$REQ_FILE" --graph "$GRAPH" --ranges "$RANGES" \
            --out "$OUT_FILE" --threads $t 2>/dev/null
        ROW=$(extract_python "strong" "$t" "$STRONG_DEPTH" "$run" "$OUT_FILE")
        echo "$ROW" >> "$SCALING_CSV"
    done
    echo "done"
done

# ═══════════════════════════════════════════════════════════════════════════════
#  PHASE 3: Weak Scaling (Gustafson's Law) - 30 runs per config
#
#  Increase graph size proportionally with thread count:
#    depth=3 / 1 thread, depth=5 / 2 threads, depth=8 / 4 threads, depth=12 / 8 threads
# ═══════════════════════════════════════════════════════════════════════════════
echo ""
echo "═══ PHASE 3: Weak scaling ($RUNS runs per config) ═══"

WEAK_DEPTHS=(3 5 8 12)
WEAK_THREADS=(1 2 4 8)

echo "--- Weak Scaling: Rust ---"
for i in 0 1 2 3; do
    d=${WEAK_DEPTHS[$i]}
    t=${WEAK_THREADS[$i]}
    REQ_FILE="$TMPDIR/req_weak_rust_d${d}_t${t}.json"
    gen_request $d "parallel" $t "$REQ_FILE"
    echo -n "  depth=$d threads=$t: "
    for run in $(seq 1 $RUNS); do
        OUT_FILE="$TMPDIR/weak_rust_d${d}_t${t}_r${run}.json"
        "$BIN" --request "$REQ_FILE" --graph "$GRAPH" --ranges "$RANGES" \
               --out "$OUT_FILE" --algo ppr --max-iter $MAX_ITER 2>/dev/null
        ROW=$(extract_rust "weak" "$t" "$d" "$run" "$OUT_FILE")
        echo "$ROW" >> "$SCALING_CSV"
    done
    echo "done"
done

echo "--- Weak Scaling: Python ---"
for i in 0 1 2 3; do
    d=${WEAK_DEPTHS[$i]}
    t=${WEAK_THREADS[$i]}
    REQ_FILE="$TMPDIR/req_weak_py_d${d}_t${t}.json"
    gen_request $d "parallel" $t "$REQ_FILE"
    echo -n "  depth=$d threads=$t: "
    for run in $(seq 1 $RUNS); do
        OUT_FILE="$TMPDIR/weak_python_d${d}_t${t}_r${run}.json"
        "$PY" "$PYDIR/ppr_parallel_baseline.py" \
            --request "$REQ_FILE" --graph "$GRAPH" --ranges "$RANGES" \
            --out "$OUT_FILE" --threads $t 2>/dev/null
        ROW=$(extract_python "weak" "$t" "$d" "$run" "$OUT_FILE")
        echo "$ROW" >> "$SCALING_CSV"
    done
    echo "done"
done

# ═══════════════════════════════════════════════════════════════════════════════
#  PHASE 4: Iteration Convergence Logs (for Rust Plotters visualization)
#
#  Run Rust (sequential + parallel) and Python (sequential + parallel) once
#  each with --iter-log to capture per-iteration PPR convergence state.
# ═══════════════════════════════════════════════════════════════════════════════
echo ""
echo "═══ PHASE 4: Iteration convergence logs ═══"

# Rust sequential (1 thread, depth=12)
gen_request 12 "sequential" 1 "$TMPDIR/req_iter_rust_seq.json"
"$BIN" --request "$TMPDIR/req_iter_rust_seq.json" \
       --graph "$GRAPH" --ranges "$RANGES" \
       --out "$TMPDIR/iter_rust_seq.json" \
       --algo ppr --max-iter $MAX_ITER \
       --iter-log "$ITERDIR/iter_rust_seq.csv"
echo "  Rust sequential: $(wc -l < "$ITERDIR/iter_rust_seq.csv") rows"

# Rust parallel (4 threads, depth=12)
gen_request 12 "parallel" 4 "$TMPDIR/req_iter_rust_par.json"
"$BIN" --request "$TMPDIR/req_iter_rust_par.json" \
       --graph "$GRAPH" --ranges "$RANGES" \
       --out "$TMPDIR/iter_rust_par.json" \
       --algo ppr --max-iter $MAX_ITER \
       --iter-log "$ITERDIR/iter_rust_par.csv"
echo "  Rust parallel:   $(wc -l < "$ITERDIR/iter_rust_par.csv") rows"

# Python sequential (depth=12)
"$PY" "$PYDIR/ppr_baseline.py" \
      --request "$TMPDIR/req_iter_rust_seq.json" \
      --graph "$GRAPH" --ranges "$RANGES" \
      --out "$TMPDIR/iter_python_seq.json" \
      --iter-log "$ITERDIR/iter_python_seq.csv"
echo "  Python sequential: $(wc -l < "$ITERDIR/iter_python_seq.csv") rows"

# Python parallel (4 threads, depth=12)
"$PY" "$PYDIR/ppr_parallel_baseline.py" \
      --request "$TMPDIR/req_iter_rust_par.json" \
      --graph "$GRAPH" --ranges "$RANGES" \
      --out "$TMPDIR/iter_python_par.json" \
      --threads 4 \
      --iter-log "$ITERDIR/iter_python_par.csv"
echo "  Python parallel:   $(wc -l < "$ITERDIR/iter_python_par.csv") rows"

# ═══════════════════════════════════════════════════════════════════════════════
#  PHASE 5: Generate All Plots
# ═══════════════════════════════════════════════════════════════════════════════
echo ""
echo "═══ PHASE 5: Generating plots ═══"

# 5a: Python-generated scaling plots (strong, weak, rust-vs-python)
"$PY" "$PYDIR/plot_scaling.py" "$SCALING_CSV" "$PLOTDIR"
echo "  Scaling plots saved to $PLOTDIR/"

# 5b: Rust Plotters convergence plots
"$VIS" \
    --input "$ITERDIR/iter_rust_seq.csv" --label "Rust sequential" \
    --input "$ITERDIR/iter_rust_par.csv" --label "Rust parallel (4T)" \
    --output "$PLOTDIR/convergence_rust.png" \
    --title "Rust PPR Convergence (depth=12)"

"$VIS" \
    --input "$ITERDIR/iter_python_seq.csv" --label "Python sequential" \
    --input "$ITERDIR/iter_python_par.csv" --label "Python parallel (4T)" \
    --output "$PLOTDIR/convergence_python.png" \
    --title "Python PPR Convergence (depth=12)"

"$VIS" \
    --input "$ITERDIR/iter_rust_seq.csv" --label "Rust seq" \
    --input "$ITERDIR/iter_rust_par.csv" --label "Rust par (4T)" \
    --input "$ITERDIR/iter_python_seq.csv" --label "Python seq" \
    --input "$ITERDIR/iter_python_par.csv" --label "Python par (4T)" \
    --output "$PLOTDIR/convergence_all.png" \
    --title "PPR Convergence - All Implementations"

echo "  Convergence plots saved to $PLOTDIR/"

# ═══════════════════════════════════════════════════════════════════════════════
#  Cleanup: remove temporary raw JSON files
# ═══════════════════════════════════════════════════════════════════════════════
echo ""
echo "Cleaning up temporary files..."
rm -rf "$TMPDIR"

echo ""
echo "═══════════════════════════════════════════════════════"
echo "  ALL DONE"
echo ""
echo "  Report outputs:"
echo "    CSV:   $SCALING_CSV ($(wc -l < "$SCALING_CSV") rows)"
echo "    Logs:  $ITERDIR/ ($(ls "$ITERDIR"/*.csv 2>/dev/null | wc -l) files)"
echo "    Plots: $PLOTDIR/ ($(ls "$PLOTDIR"/*.png 2>/dev/null | wc -l) charts)"
echo "═══════════════════════════════════════════════════════"
