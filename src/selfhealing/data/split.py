"""Temporal partition: train on the past, evaluate on the future."""

import pandas as pd

from selfhealing.data.contracts import ContractError

BLOCKS = ("train", "valid", "test", "drift_sim")


def temporal_split(
    frame: pd.DataFrame, train_end: str, valid_end: str, test_end: str
) -> dict[str, pd.DataFrame]:
    """Split by date. Each boundary day belongs entirely to the earlier block."""
    ends = [
        pd.Timestamp(value) + pd.Timedelta(days=1) for value in (train_end, valid_end, test_end)
    ]
    if ends != sorted(set(ends)):
        raise ContractError("Split dates must be strictly increasing")

    edges = [pd.Timestamp.min, *ends, pd.Timestamp.max]
    stamps = frame["timestamp"]
    blocks = {
        name: frame[(stamps >= start) & (stamps < end)]
        for name, start, end in zip(BLOCKS, edges[:-1], edges[1:], strict=True)
    }
    empty = [name for name, block in blocks.items() if block.empty]
    if empty:
        raise ContractError(f"Empty blocks: {empty}")
    return blocks
