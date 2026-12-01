"""
Command-line interface for 1D and multi-channel segmentation.

Reads a tab-delimited text file into a NumPy array and runs either the 1D or multi-channel solver depending on the
`--multi` flag.
"""
import numpy as np
import argparse

from OptSegCalc import (
    OptSegCalc,
    print_segments,
)

from MultiChannelSegCalc import (
    MultiChannelSegCalc,
    print_multi_channel_segments,
)

def read_signal_file(filepath: str, *, table: bool = False) -> np.ndarray:
    """
    Read signal data from a tab-separated text file.
    Each line contains one or more columns of values separated by tabs.

    Args:
        filepath: Path to the input text file

    Returns:
        np.ndarray: Array of signal values from all columns
    """
    return np.loadtxt(filepath, delimiter='\t', dtype=np.float64, ndmin=2 if table else 0)


def segment(x: np.ndarray, p: float, q: int):
    """
    Segment a signal using dynamic programming.

    Args:
        x: Input signal (numpy 1d array)
        p: Penalty parameter
        q: Maximum segment length

    Returns:
        s: numpy Array of segments. Shaped (n, 3), each row in format [start, end, average]
        c: Total cost value of optimal segmentation
    """
    SegCalc = OptSegCalc(x, q, p)
    SegCalc.calculate_costs()
    return SegCalc.optimal_segmentation, SegCalc.optimal_cost

def segment_multi_channel(x: np.ndarray, p: float, q: int):
    """
    Similar to segment but with multiple channels.

    Args:
        x: Input signal (one observation per row and one channel per column)
        p: Penalty parameter
        q: Maximum segment length

    Returns:
        s: Segment rows in format [start, end, mean_1, ..., mean_d]
        c: Total cost value of optimal segmentation
    """
    SegCalc = MultiChannelSegCalc(x, q, p)
    SegCalc.calculate_costs()
    return SegCalc.optimal_segmentation, SegCalc.optimal_cost


def parse_switch(value: str) -> bool:
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    raise argparse.ArgumentTypeError("expected True or False")


def main():
    parser = argparse.ArgumentParser(description='Process signal data from a text file.')
    parser.add_argument('--filepath', type=str, required=True, help='Path to the input text file')
    parser.add_argument('--penalty', type=float, required=True, help='Penalty parameter')
    parser.add_argument('--max_len', type=int, required=True, help='Maximum segment length')
    parser.add_argument('--multi', '--is_multi_channel', dest='multi', nargs='?', const=True,
                        default=False, type=parse_switch, help='use shared cuts across all columns')
    args = parser.parse_args()

    if args.max_len < 1 or not np.isfinite(args.penalty) or args.penalty < 0:
        parser.error("maximum length must be positive and the penalty finite and nonnegative")
    try:
        seq = read_signal_file(args.filepath, table=True)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not seq.size or not np.all(np.isfinite(seq)):
        parser.error("expected at least one observation, with only finite values")
    if args.multi:
        segments, cost = segment_multi_channel(seq, args.penalty, args.max_len)
        print_multi_channel_segments(segments, cost)
        return

    if seq.shape[1] != 1:
        parser.error("use --multi for more than one column")
    segments, cost = segment(seq[:, 0], args.penalty, args.max_len)
    print_segments(segments, cost)


if __name__ == '__main__':
    main()
