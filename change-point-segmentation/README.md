# Change-point segmentation

Fit a piecewise-constant signal with as few cuts as the data support. Each additional cut costs a penalty `p`. A maximum segment length `q` bounds how far back the solver can look. For multiple channels, all channels share the cuts and each has its own fitted mean.

## Try two channels

From this directory, using Python 3.10 or later:

```sh
python -m pip install numpy
python segment.py --filepath example.tsv --multi --penalty 2 --max_len 6
```

The six observations in the example contain two plateaus. Output columns are the first and last observation (1-based, inclusive), followed by the mean of each channel. The last line gives the total cost.

```text
1 3 1.000 8.000
4 6 6.000 2.000
2.000
```

For a single channel, supply a one-column file and omit `--multi`. Run `python -m unittest test_segmentation` to compare the solvers with an exhaustive search over all legal partitions of small synthetic signals.

## How the solver chooses cuts

For each prefix ending at observation *i*, the dynamic program considers every legal final segment. It adds that segment’s squared error to the best cost for the preceding prefix, plus a cut penalty. A table of chosen segment lengths lets it recover the boundaries by walking backwards. The first segment pays no cut penalty.

Prefix sums of the signal and its square make the error calculation constant time per channel for each candidate. With *n* observations, maximum length *q*, and *d* channels, the algorithm takes O(*n* × min(*n*, *q*) × *d*) time. The candidate arrays are reused at each observation.

## Measurements

The archived one-channel study varied the signal length and maximum segment length. At *q* = 50, the original timing sweep recorded median runs of **16.7 ms** for 1,000 observations and **318 ms** for 20,000. Memory measurements cover inputs through 40,000 observations and include the Python process and NumPy. The current implementation accumulates costs in double precision.

| Measurement | Archived results |
| --- | --- |
| Runtime | [Plot](results/time_vs_n_by_q.png) · [Median measurements](results/aggregate_results.csv) |
| Peak process memory | [Plot](results/mem_vs_n_by_q.png) · [Median measurements](results/mem_aggregate.csv) |

To run a smaller sweep on your machine:

```sh
python -m pip install matplotlib
python benchmark_segmentation.py --ns 1000,2000 --qs 10,50 --trials 3 --plot
python mem_benchmark_segmentation.py --ns 1000,2000 --qs 10,50 --trials 3 --plot
```

On Windows, install `psutil` before running the memory benchmark. That benchmark starts a fresh process for every measurement.

## Authorship

Roee Tekoah wrote the core segmentation logic. As recorded in the original report, ChatGPT assisted with vectorizing the candidate squared-error calculations in NumPy. Synthetic benchmark sequences and plots were developed with ChatGPT assistance.
