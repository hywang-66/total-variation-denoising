"""Synthetic test images and noise estimation.

All images are 2-D NumPy arrays of shape (H, W) with clean values in [0, 1].
Noise is additive Gaussian and is NOT clipped, so the observation model
f = u + noise holds exactly (see the Track I guide, page 3).
"""

import numpy as np


def make_image(seed, size=96, sigma=0.1):
    """test image: 4 rectangles and 2 disks on a background.

    Generate rectangles and disks with different intensities: clean image & noisy image.

    Parameters
    ----------
    seed : int      random seed
    size : int      image size(size, size)
    sigma : float   weight of Gaussian noise

    Returns
    -------
    clean : (size, size) array, ground truth
    noisy : (size, size) array, clean + sigma * N(0, 1)
    """
    rng = np.random.default_rng(seed)
    clean = np.full((size, size), 0.15)
    yy, xx = np.mgrid[:size, :size]# yy row index, xx col index

    for _ in range(4):
        row, col = rng.integers(0, size - 20, size=2)
        height, width = rng.integers(10, 22, size=2)
        clean[row:row + height, col:col + width] = rng.uniform(0.3, 0.9)

    for _ in range(2):
        cy, cx = rng.integers(15, size - 15, size=2)
        radius = rng.integers(6, 14)
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 < radius ** 2
        clean[mask] = rng.uniform(0.3, 0.9)

    noisy = clean + sigma * rng.normal(size=clean.shape)
    return clean, noisy


def texture_region(size=96):
    """Location of the checkerboard in the stress image: (row slice, col slice)."""
    start = size // 4
    stop = start + (size // 2)
    return slice(start, stop), slice(start, stop)


def make_texture_image(seed, size=96, sigma=0.05, period=1, amplitude=0.1):
    """Stress image: the normal test image plus a checkerboard texture patch.
                     clean + checkerboard(texture region) + noise(whole image)
    
    Parameters
    ----------
    period : int        side length (pixels) of one checkerboard square
    amplitude : float   texture contrast, the pattern alternates +/- amplitude

    Returns
    -------
    clean, noisy : (size, size) arrays
    """
    clean, _ = make_image(seed, size, sigma=0.0)
    rows, cols = texture_region(size)
    yy, xx = np.mgrid[:size, :size]
    checker = np.where((yy // period + xx // period) % 2 == 0, amplitude, -amplitude)
    clean[rows, cols] += checker[rows, cols]
    clean = np.clip(clean, 0.0, 1.0)  # clip the clean image only, never the noise

    noise_rng = np.random.default_rng([seed, 1])  # separate stream for the noise
    noisy = clean + sigma * noise_rng.normal(size=clean.shape)
    return clean, noisy


def estimate_sigma(noisy):
    """Estimate the noise standard deviation from the noisy image only.

    Parameters
    ----------
    noisy : (H, W) array

    Returns
    -------
    sigma_hat : float
    """
    usable = 2 * (noisy.shape[1] // 2)
    differences = (noisy[:, 1:usable:2] - noisy[:, :usable:2]) / np.sqrt(2.0)
    centre = np.median(differences)
    mad = np.median(np.abs(differences - centre))
    return mad / 0.67449
