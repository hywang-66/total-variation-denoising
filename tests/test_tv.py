"""Local checks for the baseline and the modification.

Run either way (pytest is optional):
    python -m pytest -q
    python tests/test_tv.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.baseline import div, grad, objective, tv_denoise
from src.data import estimate_sigma, make_image, make_texture_image
from src.metrics import mean_ci95, mse, psnr
from src.modified import adaptive_denoise, adaptive_lambda


# ---------- 1. small hand-computable examples ----------

def test_grad_hand_example():
    """check grad() function, in baseline.py"""
    u = np.array([[1.0, 2.0, 4.0],
                  [3.0, 3.0, 3.0]])
    a, b = grad(u)
    # vertical difference: row 1 - row 0, last row is zero
    assert np.allclose(a, [[2.0, 1.0, -1.0], [0.0, 0.0, 0.0]])
    # horizontal difference: next column - this column, last column is zero
    assert np.allclose(b, [[1.0, 2.0, 0.0], [0.0, 0.0, 0.0]])


def test_mse_psnr_hand_example():
    """check mse() and psnr() functions, in metrics.py"""
    clean = np.zeros((2, 2))
    estimate = np.full((2, 2), 0.1)
    assert np.isclose(mse(estimate, clean), 0.01)
    assert np.isclose(psnr(estimate, clean), 20.0)   # 10 * log10(1 / 0.01)
    assert psnr(clean, clean) == float("inf")        # zero error


def test_mean_ci95_hand_example():
    """check mean_ci95() function, in metrics.py"""
    mean, low, high = mean_ci95([1.0, 2.0, 3.0])
    assert np.isclose(mean, 2.0)
    assert np.isclose(high - mean, 1.96 * 1.0 / np.sqrt(3))


# ---------- 2. mathematical properties ----------

def test_div_is_negative_adjoint_of_grad():
    """check <grad u, p> = -<u, div p>"""
    rng = np.random.default_rng(0)
    u = rng.normal(size=(7, 5))
    p1, p2 = rng.normal(size=(7, 5)), rng.normal(size=(7, 5))
    a, b = grad(u)
    left = np.sum(a * p1) + np.sum(b * p2)    # <grad u, p>
    right = -np.sum(u * div(p1, p2))          # -<u, div p>
    assert np.isclose(left, right)


def test_constant_image_stays_constant():
    """check that tv_denoise() leaves a constant image unchanged"""
    f = np.full((16, 16), 0.4)
    u, _ = tv_denoise(f, lam=0.1, max_iter=50)
    assert np.allclose(u, 0.4)


def test_mean_is_preserved():
    """check that tv_denoise() preserves the mean of the image"""
    _, noisy = make_image(seed=0, size=32, sigma=0.1)
    u, _ = tv_denoise(noisy, lam=0.1, max_iter=100)
    assert np.isclose(u.mean(), noisy.mean())


def test_objective_lower_than_noisy_image():
    """check that tv_denoise() reduces the objective function"""
    _, noisy = make_image(seed=1, size=32, sigma=0.1)
    lam = 0.1
    u, _ = tv_denoise(noisy, lam, max_iter=200)
    assert objective(u, noisy, lam) < objective(noisy, noisy, lam)


# ---------- 3. edge / limiting cases ----------

def test_small_lambda_changes_little():
    """tv_denoise() with small lambda should not change the image much"""
    _, noisy = make_image(seed=2, size=32, sigma=0.1)
    u, _ = tv_denoise(noisy, lam=1e-4, max_iter=50)
    assert np.max(np.abs(u - noisy)) < 1e-2


def test_nonpositive_lambda_rejected():
    """tv_denoise() should raise ValueError for nonpositive lambda"""
    try:
        tv_denoise(np.zeros((4, 4)), lam=0.0)
    except ValueError:
        return
    raise AssertionError("lam = 0 should raise ValueError")


def test_stopping_rule_stops_early():
    """tv_denoise() should stop early when tol is given"""
    _, noisy = make_image(seed=3, size=32, sigma=0.1)
    _, n_iter = tv_denoise(noisy, 0.1, max_iter=1000, tol=1e-3)
    assert 1 <= n_iter < 1000


# ---------- 4. shapes, finite values, no input mutation ----------

def test_shape_finite_and_input_unchanged():
    """tv_denoise() should return same shape, finite values, and not mutate input"""
    _, noisy = make_image(seed=4, size=32, sigma=0.2)
    copy = noisy.copy()
    u, n_iter = tv_denoise(noisy, 0.1, max_iter=20)
    assert u.shape == noisy.shape
    assert np.all(np.isfinite(u))
    assert n_iter == 20
    assert np.array_equal(noisy, copy)


def test_non_square_image():
    """tv_denoise() should work on non-square images"""
    rng = np.random.default_rng(5)
    f = rng.normal(size=(10, 17))
    u, _ = tv_denoise(f, 0.1, max_iter=20)
    assert u.shape == (10, 17)


# ---------- 5. data generator and noise estimate ----------

def test_same_seed_gives_same_image():
    """make_image() should be deterministic with the same seed"""
    c1, n1 = make_image(seed=7)
    c2, n2 = make_image(seed=7)
    assert np.array_equal(c1, c2) and np.array_equal(n1, n2)


def test_estimate_sigma_on_flat_image():
    """estimate_sigma() should return the correct sigma for a flat image"""
    rng = np.random.default_rng(6)
    noisy = 0.5 + 0.1 * rng.normal(size=(96, 96))
    assert abs(estimate_sigma(noisy) - 0.1) < 0.01


def test_texture_image_shape():
    '''make_texture_image() should return a square image of the requested size'''
    clean, noisy = make_texture_image(seed=8, size=48, sigma=0.1)
    assert clean.shape == noisy.shape == (48, 48)
    assert clean.min() >= 0 and clean.max() <= 1


# ---------- 6. the modification ----------

def test_adaptive_lambda_grows_with_noise():
    """adaptive_lambda() should return a larger lambda for a noisier image"""
    _, weak = make_image(seed=9, sigma=0.05)
    _, strong = make_image(seed=9, sigma=0.20)
    assert adaptive_lambda(strong, c=1.0) > adaptive_lambda(weak, c=1.0)


def test_adaptive_uses_same_solver():
    """adaptive_denoise() should use the same solver as tv_denoise()"""
    _, noisy = make_image(seed=10, size=32, sigma=0.1)
    u_adapt, _, lam = adaptive_denoise(noisy, c=1.0, max_iter=30)
    u_fixed, _ = tv_denoise(noisy, lam, max_iter=30)
    assert np.allclose(u_adapt, u_fixed)


def test_denoising_improves_psnr():
    """adaptive_denoise() should improve PSNR over the noisy image"""
    clean, noisy = make_image(seed=11, sigma=0.1)
    u, _, _ = adaptive_denoise(noisy, c=1.0, max_iter=200)
    assert psnr(u, clean) > psnr(noisy, clean) + 5


if __name__ == "__main__":
    tests = [(name, f) for name, f in sorted(globals().items())
             if name.startswith("test_") and callable(f)]
    for name, f in tests:
        f()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} checks passed.")
