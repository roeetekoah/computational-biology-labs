import numpy as np

from SegmentDt import SegmentDt

def print_multi_channel_segments(segments: np.ndarray, total_cost: float) -> None:
    """
    Pretty-print multi-channel segments and total cost.

    Each row is formatted as: "start end mean_1 ... mean_d".

    Args:
        segments: Array of shape (k, 2+d) with [start, end, mean_1..mean_d].
        total_cost: Optimal objective value.
    """
    for row in segments:
        # First two columns are indices; the rest are per-dim means
        start, end = int(row[0]), int(row[1])
        means = " ".join(f"{value:.3f}" for value in row[2:])
        print(f"{start} {end} {means}")

    print(f"{float(total_cost):.3f}")

class MultiChannelSegCalc:
    """
    Dynamic program for multi-channel segmentation with max-length q.

    Attributes mirror the 1D version but with 2D prefix sums of shape (n+1, d).
    """
    def __init__(self, x: np.ndarray, q, p) -> None:
        if x.ndim != 2:
            raise ValueError("MultiChannelSegCalc expects a 2D array of shape (n, d)")

        self._x = np.asarray(x, dtype=np.float64)
        self._n, self._d = self._x.shape
        self._q: int = int(q)
        self._p: float = float(p)

        self._prefix_sum: np.ndarray | None = None  # (n+1, d)
        self._prefix_sum_sq: np.ndarray | None = None  # (n+1, d)

        self._costs: np.ndarray | None = None
        self._bt: np.ndarray | None = None
        self._memoized: bool = False

        self._precompute_prefix_sums()

    def _precompute_prefix_sums(self) -> None:
        """
        Compute (n+1, d) prefix sums with a leading zero row.

            After this call, for each dimension r:
                prefix_sum[i, r] = sum_{t=1}^i x[t, r]
                prefix_sum_sq[i, r] = sum_{t=1}^i x[t, r]^2
        """
        c1 = np.cumsum(self._x, axis=0)
        c2 = np.cumsum(np.square(self._x), axis=0)

        # must include leading zero for later calculations
        zero = np.zeros((1, self._d), dtype=np.float64)

        self._prefix_sum = np.vstack((zero, c1))  # (n+1, d)
        self._prefix_sum_sq = np.vstack((zero, c2))  # (n+1, d)

    # ------------------------- Prefix sums & SSE ------------------------- #
    def _sse_batch_for_end(self, starts: np.ndarray, end: int) -> np.ndarray:
        """
        Vectorized multi-channel SSE for all [s, end] with shared `end`.

        For each candidate start s, we compute per-dimension SSE and then sum over dimensions. Broadcasting shapes:
            seg_sum: (k, d) = prefix_sum[end] - prefix_sum[starts-1]
            seg_sqsum: (k, d) = prefix_sum_sq[end] - prefix_sum_sq[starts-1]
            lengths: (k, 1) so division broadcasts across d
        """
        seg_sum = self._prefix_sum[end] - self._prefix_sum[starts - 1]
        seg_sq = self._prefix_sum_sq[end] - self._prefix_sum_sq[starts - 1]

        lengths = (end - starts + 1)[:, None]
        per_dim = seg_sq - (seg_sum ** 2) / lengths
        sse_vec = per_dim.sum(axis=1)

        return sse_vec

    # ------------------------------ DP core ------------------------------ #
    def calculate_costs(self) -> None:
        """
        Fill DP table and traceback under the per-cut penalty model.

        Recurrence and initialization are identical to the 1D case.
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

        self._memoized = True

    # --------------------------- Results & I/O --------------------------- #
    @property
    def optimal_cost(self) -> float:
        """Return the optimal total cost for the full sequence."""
        if not self._memoized:
            raise AttributeError("Calculate costs first")

        return self._costs[-1]

    def _segment_row(self, L, i):
        """Return a row [start, end, mean_1..mean_d] for length L ending at i."""
        s = i - L + 1

        # mean for this segment: (d,)
        seg_mean = (self._prefix_sum[i] - self._prefix_sum[s - 1]) / L

        return SegmentDt(s, i, seg_mean)

    @property
    def optimal_segmentation(self):
        """Reconstruct the optimal segmentation as an array (k, 2+d)."""

        if not self._memoized:
            raise AttributeError("Calculate costs first")

        segments = []

        i = self._n
        while i > 0:
            L = self._bt[i]

            segment_dt = self._segment_row(L, i)
            row = np.concatenate((np.array([segment_dt.start, segment_dt.end]), segment_dt.mean), axis=0)
            segments.append(row)

            i -= L

        segments.reverse()
        return segments
