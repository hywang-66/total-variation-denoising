"""Modification: noise-adaptive choice of lambda.

The ONLY change from the baseline is how lam is chosen. The TV solver
(src/baseline.py: tv_denoise) is reused unchanged.

    baseline :  lam = lam_fixed              (one value for every image)
    modified :  lam = c * sigma_hat(f)       (one value per image)

sigma_hat is estimated from the noisy image itself (src/data.py:
estimate_sigma), so no clean image is used at test time. The constant c is
selected once on validation images and then frozen.

Why it may help: the best lam grows with the noise level. 
One fixed lam is therefore too weak for
strong noise and too strong for weak noise.

"""

from .baseline import tv_denoise
from .data import estimate_sigma


def adaptive_lambda(noisy, c):
    """lam = c * sigma_hat, with sigma_hat estimated from the noisy image."""
    return c * estimate_sigma(noisy)


def adaptive_denoise(noisy, c, tau=0.125, max_iter=300, tol=None):
    """Modified method: estimate the noise, set lam, then run the same solver.

    Returns
    -------
    u : (H, W) array     denoised image
    n_iter : int         iterations run
    lam : float          the lam that was used for this image
    """
    lam = adaptive_lambda(noisy, c)
    u, n_iter = tv_denoise(noisy, lam, tau=tau, max_iter=max_iter, tol=tol)
    return u, n_iter, lam
