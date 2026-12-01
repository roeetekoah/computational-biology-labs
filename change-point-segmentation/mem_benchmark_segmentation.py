#!/usr/bin/env python3
"""
Memory benchmark: practical space complexity for 1D optimal segmentation.

RUN:
  python3 mem_benchmark_segmentation.py --plot
  python3 mem_benchmark_segmentation.py --ns 1000,2000,5000 --qs 10,50,100 --trials 5 --plot

Outputs:
  mem_out/mem_detailed.csv
  mem_out/mem_aggregate.csv
  (if --plot) mem_out/mem_vs_n_by_q.png
              mem_out/normalized_mem_per_element.png

Assumptions:
  - Your `segment.py` is importable (same folder or on PYTHONPATH) and exposes:
        def segment(x: np.ndarray, p: float, q: int) -> (np.ndarray, float)
  - NumPy installed. Matplotlib only needed if --plot.
"""

from __future__ import annotations
import argparse, csv, json, os, platform, subprocess, sys
from pathlib import Path
from statistics import median
from typing import Iterable, List, Tuple

# --- Worker code executed in a fresh subprocess for clean peak RSS per run ---
WORKER_CODE = r"""
import json, platform, sys
import numpy as np

# Import user's segment module
import importlib
seg_mod = importlib.import_module('segment')
if not hasattr(seg_mod, 'segment'):
    raise SystemExit('segment.segment not found')

# Parse CLI args: n q p seed
n = int(sys.argv[1])
q = int(sys.argv[2])
p = float(sys.argv[3])
seed = int(sys.argv[4])

rng = np.random.default_rng(seed)
x = rng.normal(0.0, 1.0, size=n).astype(np.float64)

# Warmup to avoid cold-start artifacts
_ = seg_mod.segment(x[:min(256, n)], p, min(10, max(1, min(256, n))))

# Run full segmentation
_ = seg_mod.segment(x, p, min(q, n))

# Get peak RSS (MiB)
if platform.system() == "Windows":
    import psutil
    peak_mib = psutil.Process().memory_info().peak_wset / (1024.0 * 1024.0)
else:
    import resource
    usage = resource.getrusage(resource.RUSAGE_SELF)
    peak = usage.ru_maxrss
    # macOS gives bytes, Linux gives kilobytes
    if platform.system() == 'Darwin':
        peak_mib = peak / (1024.0 * 1024.0)
    else:
        peak_mib = peak / 1024.0  # KB -> MiB (Linux)

print(json.dumps({'peak_mib': float(peak_mib)}))
"""

def run_worker(n: int, q: int, p: float, seed: int) -> float:
    """Spawn a worker process, run segmentation once, return peak RSS (MiB)."""
    cmd = [sys.executable, "-c", WORKER_CODE, str(n), str(q), str(p), str(seed)]
    out = subprocess.check_output(cmd, text=True, cwd=Path(__file__).resolve().parent)
    data = json.loads(out.strip())
    return float(data["peak_mib"])

def run_benchmarks(ns: Iterable[int], qs: Iterable[int], p: float,
                   trials: int, seed: int):
    detailed = []  # rows: n,q,p,trial,peak_mib
    aggregate = [] # rows: n,q,p,median_peak_mib
    for n in ns:
        for q in qs:
            peaks = []
            for t in range(trials):
                s = seed + 1000 * t + 7 * n + 13 * q
                peak_mib = run_worker(n, q, p, s)
                peaks.append(peak_mib)
                detailed.append((n, q, p, t, peak_mib))
            aggregate.append((n, q, p, median(peaks)))
    return detailed, aggregate

def write_csv(rows, header, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)

def plot_from_csv(agg_csv: Path, outdir: Path) -> None:
    import matplotlib.pyplot as plt
    import csv
    from collections import defaultdict

    data = []
    with agg_csv.open('r', newline='') as f:
        r = csv.DictReader(f)
        for row in r:
            data.append({
                'n': int(row['n']),
                'q': int(row['q']),
                'p': float(row['p']),
                'median_peak_mib': float(row['median_peak_mib']),
            })

    by_q = defaultdict(list)
    for row in data:
        by_q[row['q']].append(row)
    for q, rows in by_q.items():
        rows.sort(key=lambda d: d['n'])

    outdir.mkdir(parents=True, exist_ok=True)

    # 1) Peak MiB vs n (separate line per q)
    plt.figure()
    for q, rows in sorted(by_q.items()):
        ns = [r['n'] for r in rows]
        ys = [r['median_peak_mib'] for r in rows]
        plt.plot(ns, ys, marker='o', label=f"q={q}")
    plt.xlabel("Sequence length n")
    plt.ylabel("Peak memory (MiB)")
    plt.title("Peak RSS vs n (separate lines per q)")
    plt.legend(); plt.grid(True, linestyle=":"); plt.tight_layout()
    plt.savefig(outdir / "mem_vs_n_by_q.png", dpi=140)

    # 2) Normalized by n  (expect ~flat if O(n) space)
    plt.figure()
    for q, rows in sorted(by_q.items()):
        ns = [r['n'] for r in rows]
        ys_norm = [r['median_peak_mib'] / r['n'] for r in rows]
        plt.plot(ns, ys_norm, marker='o', label=f"q={q}")
    plt.xlabel("Sequence length n")
    plt.ylabel("Peak memory / n   [MiB per element]")
    plt.title("Normalized peak memory vs n (expect ~flat if O(n) space)")
    plt.legend(); plt.grid(True, linestyle=":"); plt.tight_layout()
    plt.savefig(outdir / "normalized_mem_per_element.png", dpi=140)

def parse_list(s: str) -> List[int]:
    return [int(x) for x in s.split(",") if x.strip()]

def main():
    ap = argparse.ArgumentParser(description="Memory (space) benchmark for 1D segmentation")
    ap.add_argument("--outdir", type=Path, default=Path("./mem_out"))
    ap.add_argument("--p", type=float, default=0.1)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ns", type=str, default="1000,2000,5000,10000,20000,40000")
    ap.add_argument("--qs", type=str, default="10,20,50,100,200")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    ns = parse_list(args.ns); qs = parse_list(args.qs)
    detailed, aggregate = run_benchmarks(ns, qs, args.p, args.trials, args.seed)

    det_csv = args.outdir / "mem_detailed.csv"
    agg_csv = args.outdir / "mem_aggregate.csv"
    write_csv(detailed, ["n", "q", "p","trial","peak_mib"], det_csv)
    write_csv(aggregate, ["n", "q", "p","median_peak_mib"], agg_csv)

    print(f"Wrote: {det_csv}")
    print(f"Wrote: {agg_csv}")

    if args.plot:
        plot_from_csv(agg_csv, args.outdir)
        print(f"Plots in: {args.outdir}")


if __name__ == "__main__":
    main()
