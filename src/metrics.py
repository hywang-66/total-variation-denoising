"""Quality metrics and simple statistics."""

import numpy as np


def mse(estimate, clean):
    """Mean squared error over all pixels (smaller is better)."""
    return float(np.mean((estimate - clean) ** 2))


def psnr(estimate, clean):
    """Peak signal-to-noise ratio in dB for images in [0, 1] (larger is better).

    PSNR = 10 * log10(1 / MSE). Returns inf when the error is exactly zero.
    """
    error = mse(estimate, clean)
    if error == 0:
        return float("inf")
    return float(10 * np.log10(1.0 / error))


def mean_ci95(values):
    """Mean and 95% confidence interval of a list of paired differences.

    Uses the normal approximation mean +/- 1.96 * std / sqrt(n). Each value
    must come from an independent image (not from individual pixels).

    Returns
    -------
    mean, low, high : floats
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(values.mean())
    if n < 2:
        return mean, mean, mean
    half_width = 1.96 * values.std(ddof=1) / np.sqrt(n)
    return mean, mean - half_width, mean + half_width
