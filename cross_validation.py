"""
cross_validation.py
===================

Expanding-window time-series cross-validation with 3 folds, used uniformly
across all model x exogenous-group combinations.  Each fold holds out the
final ``h`` days of the (current) history; the training window grows
from fold to fold.

For a series of length N and 3 folds with horizon h:

    fold 1: train = [0, N-3h),  test = [N-3h, N-2h)
    fold 2: train = [0, N-2h),  test = [N-2h, N-h)
    fold 3: train = [0, N-h),   test = [N-h,  N)

This is the canonical expanding-origin scheme from
Fildes, Ma & Kolassa (2022).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Iterator, List, Tuple

DEVICE = "cpu"


@dataclass
class CVFold:
    fold: int
    train_end: int  # exclusive
    test_start: int
    test_end: int   # exclusive


def expanding_window(n: int, h: int = 28, n_folds: int = 3,
                     min_train_size: int = 365) -> List[CVFold]:
    """Generate ``n_folds`` expanding-window folds.

    Args:
        n: series length
        h: forecast horizon per fold
        n_folds: number of folds
        min_train_size: minimum training window for fold 1
    """
    folds: List[CVFold] = []
    total_test = n_folds * h
    if n - total_test < min_train_size:
        # fall back: as many folds as fit
        n_folds = max(1, (n - min_train_size) // h)
        total_test = n_folds * h
    for i in range(n_folds):
        train_end = n - total_test + i * h
        test_start = train_end
        test_end = train_end + h
        folds.append(CVFold(fold=i + 1, train_end=train_end,
                            test_start=test_start, test_end=test_end))
    return folds


if __name__ == "__main__":
    for f in expanding_window(2000, h=28, n_folds=3):
        print(f)
