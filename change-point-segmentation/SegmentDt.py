"""Simple data container for a single segment (kept for compatibility)."""

class SegmentDt:
    """
    3-field record for a single segment.

    Attributes:
        start (int): 1-based inclusive start index.
        end (int): 1-based inclusive end index.
        mean: Either a float (1D) or a 1D array of per-dimension means (multi-D).
    """
    def __init__(self, start, end, mean):
        self.start = start
        self.end = end
        self.mean = mean
