"""Baseline: Chambolle (2004) total-variation (TV) denoising with a fixed lambda.
"""

import numpy as np


def grad(u):
    """Forward differences, zero on the last row / column (guide, page 2).

    Parameters
    ----------
    u : (H, W) array

    Returns
    -------
    a : (H, W) array, vertical difference   a[i, j] = u[i+1, j] - u[i, j]
    b : (H, W) array, horizontal difference b[i, j] = u[i, j+1] - u[i, j]
    """
    a, b = np.zeros_like(u), np.zeros_like(u)
    a[:-1] = u[1:] - u[:-1]
    b[:, :-1] = u[:, 1:] - u[:, :-1]
    return a, b


def div(a, b):
    """Discrete divergence, defined so that <grad u, p> = -<u, div p>.

    Parameters
    ----------
    a, b : (H, W) arrays, the two components of a vector field p

    Returns
    -------
    (H, W) array
    """
    out = np.zeros_like(a)
    out[:-1] += a[:-1]
    out[1:] -= a[:-1]
    out[:, :-1] += b[:, :-1]
    out[:, 1:] -= b[:, :-1]
    return out


def total_variation(u):
    """TV(u) = sum over pixels of sqrt(D1u^2 + D2u^2)."""
    a, b = grad(u)
    return float(np.sum(np.sqrt(a ** 2 + b ** 2)))


def objective(u, f, lam):
    """minimise  F(u) = 1/2 * ||u - f||^2  +  lam * TV(u)
    
    f   : noisy image, shape (H, W)
    u   : denoised image, shape (H, W)
    lam : positive smoothing weight (larger = smoother)
    
    """
    return 0.5 * float(np.sum((u - f) ** 2)) + lam * total_variation(u)


def tv_denoise(f, lam, tau=0.125, max_iter=300, tol=None):
    """Chambolle TV denoising.

    p^0     = 0
    g^k     = grad( div(p^k) - f / lam )
    p^{k+1} = (p^k + tau * g^k) / (1 + tau * |g^k|)      (per pixel)
    u^{k+1} = f - lam * div(p^{k+1})

    with tau = 1/8. Work and memory per iteration are O(H * W).

    Parameters
    ----------
    f : (H, W) array     noisy image (not modified)
    lam : float > 0      smoothing weight
    tau : float          step size, 1/8 as in the guide
    max_iter : int       iteration cap
    tol : float or None  if given, stop early when the relative change
                         ||u_new - u_old|| / ||u_old|| falls below tol.
                         If None, exactly max_iter iterations are run.

    Returns
    -------
    u : (H, W) array     denoised image
    n_iter : int         number of iterations actually run
    """
    if lam <= 0:
        raise ValueError("lam must be positive")
    f = np.asarray(f, dtype=float)

    p1 = np.zeros_like(f)
    p2 = np.zeros_like(f)
    u = f.copy()
    n_iter = 0

    for k in range(max_iter):
        # 1) gradient of (div p - f / lam)
        g1, g2 = grad(div(p1, p2) - f / lam)

        # 2) per-pixel fixed-point update; the denominator keeps |p| <= 1
        norm_g = np.sqrt(g1 ** 2 + g2 ** 2)
        p1 = (p1 + tau * g1) / (1.0 + tau * norm_g)
        p2 = (p2 + tau * g2) / (1.0 + tau * norm_g)

        # 3) recover the image from the dual variable
        u_new = f - lam * div(p1, p2)
        n_iter = k + 1

        # 4) optional stopping rule on the relative change of u
        if tol is not None:
            change = np.linalg.norm(u_new - u) / max(np.linalg.norm(u), 1e-12)
            if change < tol:
                u = u_new
                break
        u = u_new

    return u, n_iter


def baseline_denoise(noisy, lam, tau=0.125, max_iter=300, tol=None):
    """Baseline method: the same fixed lam for every image."""
    return tv_denoise(noisy, lam, tau=tau, max_iter=max_iter, tol=tol)
