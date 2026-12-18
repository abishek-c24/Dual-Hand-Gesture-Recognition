"""Shared feature contract for recording, training and live inference."""

import csv
from pathlib import Path

import numpy as np

CHANNELS = ("F1", "F2", "F3", "F4", "F5", "AX", "AY", "AZ")
HEADER = ["recording", *(f"{h}_{c}" for h in "RL" for c in CHANNELS), "gesture"]
DATA = Path(__file__).parent / "data" / "recordings.csv"
OUTPUT = Path(__file__).parent / "models"


def features(values):
    raw = np.asarray(values, dtype=np.float32).reshape(-1, 16)
    right, left = np.split(raw, 2, axis=1)
    r = right[:, :5].sum(axis=1)
    l = left[:, :5].sum(axis=1)
    return np.column_stack((raw, right - left, r, l, abs(r - l)))


def dataset(path=DATA):
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != HEADER:
            raise ValueError("Unexpected sensor columns")
        rows = list(reader)
    if any(len(row) != len(HEADER) for row in rows):
        raise ValueError("Incomplete sensor record")
    return (features([row[1:-1] for row in rows]),
            np.array([row[-1] for row in rows]),
            np.array([row[0] for row in rows]))


def holdout(labels, recordings):
    """Keep the final fifth of each label's files together for testing."""
    test = np.zeros(len(labels), dtype=bool)
    for label in np.unique(labels):
        ids = np.unique(recordings[labels == label])
        if len(ids) < 2:
            raise ValueError(f"Record at least twice for {label}")
        test |= np.isin(recordings, ids[-max(1, len(ids) // 5):])
    if set(labels[~test]) != set(labels):
        raise ValueError("Each recording must contain only one gesture")
    return test
