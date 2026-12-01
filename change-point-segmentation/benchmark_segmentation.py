#!/usr/bin/env python3
"""
Benchmark script: practical complexity analysis for 1D optimal segmentation.

This script:
1) Generates synthetic 1D sequences of various lengths n.
2) Runs your segmenter with different q values (max segment length).
3) Measures wall-clock runtime.
4) Writes detailed results to CSV, and a compact aggregated CSV (median over trials).
5) Optionally plots figures if --plot is provided.

Assumptions:
- You have `segment.py` in the same directory (or on PYTHONPATH),
  with a function `segment(x, p, q)` returning (segments, total_cost).
- Uses only standard library + numpy + matplotlib (for plotting).
"""

import argparse
import csv
import importlib
import time
from pathlib import Path
from statistics import median
from typing import Iterable, List, Tuple

import numpy as np


def load_segment_module():
    """
    Import `segment.py` from the current working directory (or PYTHONPATH).
    Expects a function: segment(x: np.ndarray, p: float, q: int) -> (np.ndarray, float)
    """
    try:
        seg_mod = importlib.import_module("segment")
        if not hasattr(seg_mod, "segment"):
            raise ImportError("segment.segment not found")
        return seg_mod
    except Exception as e:
        raise SystemExit(f"ERROR: Failed to import 'segment.py'. Ensure it's in the same folder. Details: {e}")


def timed_call(fn, *args, **kwargs) -> float:
    """Return elapsed time in seconds for a callable."""
    t0 = time.perf_counter()
    fn(*args, **kwargs)
    t1 = time.perf_counter()
    return t1 - t0


def run_benchmarks(
    ns: Iterable[int],
    qs: Iterable[int],
    p: float,
    trials: int,
    rng_seed: int,
) -> Tuple[List[Tuple[int,int,float,int,float]], List[Tuple[int,int,float,float]]]:
    """
    Run benchmarks for all (n, q), repeat 'trials' times each.

    Returns:
        detailed_rows: list of (n, q, p, trial_idx, elapsed_s)
        aggregate_rows: list of (n, q, p, median_elapsed_s)
    """
    seg_mod = load_segment_module()
    detailed_rows: List[Tuple[int,int,float,int,float]] = []
    aggregate_rows: List[Tuple[int,int,float,float]] = []

    rng = np.random.default_rng(rng_seed)

    for n in ns:
        # Generate one sequence per n and reuse across qs for fairness
        x = rng.normal(loc=0.0, scale=1.0, size=n).astype(np.float64)

        # Warmup: small run to trigger imports/JIT, etc.
        _ = seg_mod.segment(x[: min(256, n)], p, min(10, max(1, min(256, n))))

        for q in qs:
            # Ensure q>=1, and cap to n
            q_eff = int(min(max(1, q), n))

            times = []
            for trial in range(trials):
                elapsed = timed_call(seg_mod.segment, x, p, q_eff)
                times.append(elapsed)
                detailed_rows.append((n, q_eff, p, trial, elapsed))

            aggregate_rows.append((n, q_eff, p, median(times)))

    return detailed_rows, aggregate_rows


def write_csv(rows, header: List[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)


def plot_from_csv(aggregate_csv: Path, outdir: Path) -> None:
    """
    Produce two plots:
    1) time_vs_n_by_q.png: elapsed (ms) vs n, separate line per q
    2) normalized_time_vs_n_by_q.png: (elapsed / (n*q)) vs n, separate line per q
       This should be ~flat if T(n,q) ~ c * n * q.
    """
    import matplotlib.pyplot as plt
    import csv
    from collections import defaultdict

    # Read aggregate CSV
    data = []
    with aggregate_csv.open("r", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            data.append({
                "n": int(row["n"]),
                "q": int(row["q"]),
                "p": float(row["p"]),
                "median_elapsed_s": float(row["median_elapsed_s"]),
            })

    # Group by q
    by_q = defaultdict(list)
    for row in data:
        by_q[row["q"]].append(row)

    # Sort each group's rows by n
    for q, rows in by_q.items():
        rows.sort(key=lambda d: d["n"])

    outdir.mkdir(parents=True, exist_ok=True)

    # 1) elapsed vs n
    plt.figure()
    for q, rows in sorted(by_q.items()):
        ns = [r["n"] for r in rows]
        ys_ms = [1e3 * r["median_elapsed_s"] for r in rows]
        plt.plot(ns, ys_ms, marker="o", label=f"q={q}")
    plt.xlabel("Sequence length n")
    plt.ylabel("Median runtime (ms)")
    plt.title("Runtime vs n (separate lines per q)")
    plt.legend()
    plt.grid(True, which="both", linestyle=":")
    plt.tight_layout()
    plt.savefig(outdir / "time_vs_n_by_q.png", dpi=140)

    # 2) normalized elapsed/(n*q) vs n
    plt.figure()
    for q, rows in sorted(by_q.items()):
        ns = [r["n"] for r in rows]
        ys_norm = [r["median_elapsed_s"] / (r["n"] * r["q"]) for r in rows]
        plt.plot(ns, ys_norm, marker="o", label=f"q={q}")
    plt.xlabel("Sequence length n")
    plt.ylabel("Median runtime / (n·q)   [s / (n·q)]")
    plt.title("Normalized runtime vs n (expect ~flat if O(n·q))")
    plt.legend()
    plt.grid(True, which="both", linestyle=":")
    plt.tight_layout()
    plt.savefig(outdir / "normalized_time_vs_n_by_q.png", dpi=140)


def main():
    ap = argparse.ArgumentParser(description="Benchmark practical complexity for 1D segmentation")
    ap.add_argument("--outdir", type=Path, default=Path("./bench_out"), help="Output directory for CSVs and plots")
    ap.add_argument("--p", type=float, default=0.1, help="Per-cut penalty")
    ap.add_argument("--trials", type=int, default=3, help="Trials per (n,q)")
    ap.add_argument("--seed", type=int, default=123, help="RNG seed for reproducibility")
    ap.add_argument("--ns", type=str, default="1000,2000,5000,10000,20000",
                    help="Comma-separated list of n values")
    ap.add_argument("--qs", type=str, default="10,20,50,100,200",
                    help="Comma-separated list of q values")
    ap.add_argument("--plot", action="store_true", help="Generate PNG plots as well")
    args = ap.parse_args()

    ns = [int(s) for s in args.ns.split(",") if s.strip()]
    qs = [int(s) for s in args.qs.split(",") if s.strip()]

    detailed, aggregate = run_benchmarks(ns, qs, args.p, args.trials, args.seed)

    detailed_csv = args.outdir / "detailed_results.csv"
    aggregate_csv = args.outdir / "aggregate_results.csv"
    write_csv(detailed, ["n","q","p","trial","elapsed_s"], detailed_csv)
    write_csv(aggregate, ["n","q","p","median_elapsed_s"], aggregate_csv)

    if args.plot:
        plot_from_csv(aggregate_csv, args.outdir)

    print(f"Wrote: {detailed_csv}")
    print(f"Wrote: {aggregate_csv}")
    if args.plot:
        print(f"Plots saved into: {args.outdir}")

if __name__ == "__main__":
    main()
