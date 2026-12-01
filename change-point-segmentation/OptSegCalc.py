"""Optimal 1D segmentation using dynamic programming.

This module implements the classic O(n·q) dynamic program for piecewise-constant
segmentation under a per-cut penalty. The objective minimized is:

total_cost = sum_j SSE(segment_j) + p * (k - 1)

Where k is the number of segments, SSE is the per-segment sum of squared
residuals around the segment's mean, and p>0 is a fixed penalty *per cut*.

Implementation notes
--------------------
* Prefix sums (and prefix sums of squares) allow O(1) SSE queries for any
contiguous interval [s, e]. We pad both prefix arrays with a leading zero, so
the usual difference form S[e] - S[s-1] works even when s==1.

* We encode the per-cut penalty by initializing c[0] = -p so that the first
segment pays penalty 0 and each later segment pays +p inside the
recurrence.

* The inner loop over candidate lengths L is vectorized to eliminate Python
overhead; we compute all SSE(s, i) for starts s that end at i in one NumPy
call.

Public API
----------
* print_segments: utility to print segments and the total cost with 3 decimals.
* OptSegCalc: class that computes costs and reconstructs the
optimal segmentation (start, end, mean) with 1-based indices.
"""

from typing import List, Tuple
import numpy as np

def print_segments(s: np.ndarray, c: float) -> None:
    """
    Print segments array with 3 decimal places.
    Each row contains [start, end, average].

    Args:
        s: numpy array of shape (n_segments, 3)
        c: Total cost value of optimal segmentation
    """
    for row in s:
        print(f"{int(row[0])} {int(row[1])} {np.round(row[2], 3)}")

    print(np.round(c, 3))
    return

class OptSegCalc:
    """
    Dynamic program for optimal 1D segmentation under a max-length q.

    Given a sequence x[1..n], a per-cut penalty p, and a maximum segment length
    q, this class computes the optimal segmentation that minimizes:

        sum_j SSE(s_j, e_j) + p * (k - 1),
            subject to 1 <= e_j - s_j + 1 <= q for every segment.

    Attributes:
        _x (np.ndarray): Input signal as a 1D float array of length n.
        _n (int): Length of the input signal.
        _q (int): Maximum allowed segment length.
        _p (float): Penalty per cut (i.e., per *additional* segment after the first).
        _prefix_sum (np.ndarray): Prefix sums with leading zero; shape (n+1,).
        _prefix_sum_sq (np.ndarray): Prefix sums of squares with leading zero; shape (n+1,).
        _costs (np.ndarray | None): DP table c[0..n], float64.
        _bt (np.ndarray | None): Backtrace table t[0..n] storing chosen length L* for each i.
        _memoized (bool): Whether `calculate_costs` was executed.
    """

    def __init__(self, x: np.ndarray, q, p) -> None:
        if x.ndim != 1:
            raise ValueError("OptimalSegmentationCalculator expects a 1D array (single channel)")

        self._x = np.asarray(x, dtype=np.float64)
        self._q = q
        self._p = p

        self._n = self._x.shape[0]

        self._prefix_sum = None
        self._prefix_sum_sq = None

        self._precompute_prefixes_sums()

        self._memoizied = False

        self._costs = None
        self._bt = None

    # ------------------------- Prefix sums & SSE ------------------------- #
    def _precompute_prefixes_sums(self) -> None:
        """
        Compute prefix sums with a leading zero for O(1) interval queries.

            After this call:
                prefix_sum[i] = x[1] + ... + x[i]
                prefix_sum_sq[i] = x[1]^2 + ... + x[i]^2

            with prefix_sum[0] = prefix_sum_sq[0] = 0, enabling:
            sum(s..e) = prefix_sum[e] - prefix_sum[s-1] and
            sumsq(s..e) = prefix_sum_sq[e] - prefix_sum_sq[s-1]
        """
        c1 = np.cumsum(self._x, axis=0)
        c2 = np.cumsum(np.square(self._x), axis=0)

        # must include leading zero for later calculations
        self._prefix_sum = np.concatenate(([0.0], c1))
        self._prefix_sum_sq = np.concatenate(([0.0], c2))

    def _sse_batch_for_end(self, starts: np.ndarray, end: int) -> np.ndarray:
        """
        Vectorized SSE for all segments [s, end] given an array of (possible) starts.

        The SSE for a segment [s, e] is
            SSE(s,e) = sum_{t=s}^e x_t^2 - (sum_{t=s}^e x_t)^2 / L,
        where L = e - s + 1. Using prefix sums makes this O(1) per segment.

        Args:
            starts: 1D int array of candidate starts s (1-based indices).
            end: End index e (1-based).

        Returns:
            1D float array of SSE values aligned with `starts`.
        """
        # Prefix arrays are 1-based with a leading zero, so s-1 is valid even for s==1.
        sum1 = self._prefix_sum[end] - self._prefix_sum[starts - 1]
        sum2 = self._prefix_sum_sq[end] - self._prefix_sum_sq[starts - 1]
        lengths = end - starts + 1
        # Vectorized SSE: for each start s, compute sum2 - (sum1^2)/L.
        sse_vec = sum2 - ((sum1 ** 2) / lengths)

        return sse_vec

    # ------------------------------ DP core ------------------------------ #
    def calculate_costs(self) -> None:
        """
        Fill the DP table `self._costs` and the traceback `self._bt`.

        Recurrence:
            c[i] = min_{1 <= L <= min(q, i)} [ c[i-L] + SSE(i-L+1, i) + p ]
        Initialization:
            c[0] = -p # encodes per-cut penalty so the first segment pays 0
        Traceback:
            t[i] = argmin L achieving c[i] (we store the chosen length)
        """
        self._costs = np.full(self._n + 1, np.inf, dtype=np.float64)
        self._costs[0] = -self._p

        self._bt = np.zeros(self._n + 1, dtype=np.int32)

        for i in range(1, self._n + 1):
            max_L = min(i, self._q)
            Ls = np.arange(1, max_L + 1)
            starts = i - Ls + 1

            sse_vec = self._sse_batch_for_end(starts, i)

            # costs of previous prefixes (vector)
            prev_costs = self._costs[i - Ls]

            # total candidate costs
            cand_costs = prev_costs + sse_vec + self._p

            # choose best
            j = np.argmin(cand_costs)
            self._costs[i] = cand_costs[j]
            self._bt[i] = Ls[j]

        self._memoizied = True

    @property
    def optimal_cost(self) -> float:
        """
        Return the optimal total cost for the full sequence.

        Raises:
            AttributeError: If `calculate_costs` has not been called yet.
        """
        if not self._memoizied:
            raise AttributeError("Calculate costs first")

        return self._costs[-1]

    def _segment_row(self, L: int, i: int) -> List[float]:
        """
        Return a single segment row [start, end, mean] for length L ending at i.

        Args:
            L: Segment length (number of elements).
            i: Segment end index (1-based inclusive).

        Returns:
            A list [start, end, mean] with 1-based indices and the segment mean.
        """
        s = i - L + 1
        seg_mean = (self._prefix_sum[i] - self._prefix_sum[s - 1]) / L

        return [s, i, seg_mean]

    @property
    def optimal_segmentation(self) -> np.ndarray:
        """
        Reconstruct and return the optimal segmentation as an array.

        Returns:
            Array of shape (k, 3) with rows [start, end, mean] (all 1-based).

        Raises:
            AttributeError: If `calculate_costs` has not been called yet.
        """
        if not self._memoizied:
            raise AttributeError("Calculate costs first")

        segments = []

        i = self._n
        while i > 0:
            L = self._bt[i]
            segments.append(self._segment_row(L, i))
            i -= L

        segments.reverse()
        return np.asarray(segments)
