from __future__ import annotations
import numpy as np
from typing import List, Tuple


def benjamini_hochberg(p_values: List[float], alpha: float = 0.05) -> Tuple[List[float], List[bool]]:
    """Return (corrected_p_values, significance_flags) using Benjamini-Hochberg FDR."""
    n = len(p_values)
    if n == 0:
        return [], []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    corrected = [None] * n
    for rank, (orig_idx, p) in enumerate(indexed, start=1):
        corrected[orig_idx] = min(1.0, p * n / rank)
    # Enforce monotonicity (take cumulative minimum from largest to smallest p)
    sorted_indices = [i for i, _ in sorted(enumerate(p_values), key=lambda x: x[1])]
    cummin = 1.0
    for idx in reversed(sorted_indices):
        cummin = min(cummin, corrected[idx])
        corrected[idx] = cummin
    flags = [c <= alpha for c in corrected]
    return corrected, flags


def bonferroni(p_values: List[float], alpha: float = 0.05) -> Tuple[List[float], List[bool]]:
    n = len(p_values)
    if n == 0:
        return [], []
    corrected = [min(1.0, p * n) for p in p_values]
    flags = [c <= alpha for c in corrected]
    return corrected, flags


def apply_correction(p_values: List[float], method: str, alpha: float) -> Tuple[List[float], List[bool]]:
    if method == "fdr_bh":
        return benjamini_hochberg(p_values, alpha)
    elif method == "bonferroni":
        return bonferroni(p_values, alpha)
    raise ValueError(f"Unknown correction method: {method}")
