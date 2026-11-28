"""Compare the baseline (fixed lambda) with the noise-adaptive lambda.

Usage
-----
    python run_experiments.py --config configs/smoke.json   # about 10 s
    python run_experiments.py --config configs/final.json   # a few minutes

Pipeline
--------
    Step 1  validation : choose lam (baseline) and c (adaptive) on validation images
    Step 2  test       : run all methods on independent test images
    Step 3  stress     : run on checkerboard-texture images
    Step 4  save       : CSV tables, summary, figures in results/<config name>/

Methods compared on every test image
------------------------------------
    baseline : lam = lam_fixed                    (chosen on validation)
    adaptive : lam = c * sigma_hat(noisy)         (c chosen on validation)
    ablation : lam = c * sigma_mean               (adaptive rule with sigma_hat
                                                   switched off, same c)
    oracle   : lam = c * true sigma               (reference only, uses the
                                                   true noise level; not a
                                                   fair competitor)
"""

import argparse
import csv
import json
import os
import platform
import time

import numpy as np

from src.baseline import objective, tv_denoise
from src.data import estimate_sigma, make_image, make_texture_image, texture_region
from src.metrics import mean_ci95, psnr
from src.modified import adaptive_denoise
from src.plots import make_all_figures

METHODS = ["baseline", "adaptive", "ablation", "oracle"]


# ----------------------------------------------------------------- helpers

def seed_list(block):
    """{"start": 2000, "count": 30} -> [2000, 2001, ..., 2029]"""
    return list(range(block["start"], block["start"] + block["count"]))


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def timed(function, *args, repeats=1, **kwargs):
    """Run function `repeats` times; return its result and the median time (s)."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = function(*args, **kwargs)
        times.append(time.perf_counter() - start)
    return result, float(np.median(times))


# ---------step 1: choose parameters---------

def select_parameters(cfg, solver):
    """Grid search on validation images (clean images are allowed here).

    Both methods get a grid of the same size, i.e. the same tuning budget.
    One lam (baseline) and one c (adaptive) are chosen for ALL noise levels,
    because at test time the noise level is not given to either method.

    cfg determines the grid of lam and c values, the noise levels, 
    and the number of validation images per noise level.
    """
    rows = []
    for sigma in cfg["sigmas"]:
        for seed in seed_list(cfg["validation_seeds"]):
            clean, noisy = make_image(seed, cfg["size"], sigma)
            for lam in cfg["lam_grid"]:
                u, _ = tv_denoise(noisy, lam, **solver)
                rows.append({"parameter": "lam", "value": lam, "sigma": sigma,
                             "seed": seed, "psnr": psnr(u, clean)})
            for c in cfg["c_grid"]:
                u, _, _ = adaptive_denoise(noisy, c, **solver)
                rows.append({"parameter": "c", "value": c, "sigma": sigma,
                             "seed": seed, "psnr": psnr(u, clean)})
                
    """find the best lam and c"""
    def best(parameter):
        values = cfg["lam_grid"] if parameter == "lam" else cfg["c_grid"]
        means = [np.mean([r["psnr"] for r in rows
                          if r["parameter"] == parameter and r["value"] == v])
                 for v in values]
        return values[int(np.argmax(means))]

    return best("lam"), best("c"), rows


# --------- step 2: test images ---------

def run_methods(noisy, true_sigma, lam_fixed, c, sigma_mean, solver, repeats):
    """Run all four methods on one noisy image.
        "baseline" : lam = lam_fixed
        "adaptive" : lam = c * sigma_hat(noisy)
        "ablation" : lam = c * sigma_mean
        "oracle"   : lam = c * true_sigma

    Returns {method: (denoised image, iterations, lam used, seconds)}.
    The adaptive time includes the noise estimate (its extra cost).
    """
    out = {}
    (u, it), t = timed(tv_denoise, noisy, lam_fixed, repeats=repeats, **solver)
    out["baseline"] = (u, it, lam_fixed, t)

    (u, it, lam), t = timed(adaptive_denoise, noisy, c, repeats=repeats, **solver)
    out["adaptive"] = (u, it, lam, t)

    lam = c * sigma_mean
    (u, it), t = timed(tv_denoise, noisy, lam, repeats=repeats, **solver)
    out["ablation"] = (u, it, lam, t)

    lam = c * true_sigma
    (u, it), t = timed(tv_denoise, noisy, lam, repeats=repeats, **solver)
    out["oracle"] = (u, it, lam, t)
    return out


def run_test(cfg, solver, lam_fixed, c, out_dir):
    sigma_mean = float(np.mean(cfg["sigmas"]))
    repeats = cfg["timing_repeats"]
    rows, examples = [], {}

    # warm-up run so that the first timed call is not slower (caches, imports)
    _, warm = make_image(0, cfg["size"], 0.1)
    tv_denoise(warm, 0.1, **solver)

    for sigma in cfg["sigmas"]:
        for i, seed in enumerate(seed_list(cfg["test_seeds"])):
            clean, noisy = make_image(seed, cfg["size"], sigma)
            sigma_hat = estimate_sigma(noisy)
            results = run_methods(noisy, sigma, lam_fixed, c, sigma_mean,
                                  solver, repeats)

            rows.append({"sigma": sigma, "seed": seed, "method": "noisy",
                         "lam": 0.0, "sigma_hat": sigma_hat, "iterations": 0,
                         "psnr": psnr(noisy, clean), "runtime_s": 0.0})
            for method in METHODS:
                u, it, lam, t = results[method]
                rows.append({"sigma": sigma, "seed": seed, "method": method,
                             "lam": lam, "sigma_hat": sigma_hat,
                             "iterations": it, "psnr": psnr(u, clean),
                             "runtime_s": t})

            if i == 0:  # keep the first test image of each sigma as an example
                key = f"sigma_{sigma}"
                examples[key + "_clean"] = clean
                examples[key + "_noisy"] = noisy
                examples[key + "_baseline"] = results["baseline"][0]
                examples[key + "_adaptive"] = results["adaptive"][0]

    np.savez_compressed(os.path.join(out_dir, "examples.npz"), **examples)
    return rows


# --------- step 3: stress images --------- 

def run_stress(cfg, solver, lam_fixed, c, out_dir):
    """generate stress test images with checkerboard texture.

    It stresses two things:
      1. TV prefers flat regions, so real fine texture is erased;
      2. the texture also looks like noise to estimate_sigma, so sigma_hat is
        too large and the adaptive method over-smooths (where it may hurt).
    """
    stress = cfg["stress"]
    sigma = stress["sigma"]
    rows_slice, cols_slice = texture_region(cfg["size"])
    rows, examples = [], {}

    for i, seed in enumerate(seed_list(stress["seeds"])):
        clean, noisy = make_texture_image(seed, cfg["size"], sigma,
                                          period=stress["period"],
                                          amplitude=stress["amplitude"])
        sigma_hat = estimate_sigma(noisy)
        outputs = {}
        u, _ = tv_denoise(noisy, lam_fixed, **solver)
        outputs["baseline"] = (u, lam_fixed)
        u, _, lam = adaptive_denoise(noisy, c, **solver)
        outputs["adaptive"] = (u, lam)
        u, _ = tv_denoise(noisy, c * sigma, **solver)
        outputs["oracle"] = (u, c * sigma)

        for method, (u, lam) in outputs.items():
            rows.append({
                "sigma": sigma, "seed": seed, "method": method, "lam": lam,
                "sigma_hat": sigma_hat,
                "psnr": psnr(u, clean),
                "texture_psnr": psnr(u[rows_slice, cols_slice],
                                     clean[rows_slice, cols_slice]),
                # the solver should lower the objective below that of the input
                "objective": objective(u, noisy, lam),
                "objective_noisy": objective(noisy, noisy, lam),
            })
        if i == 0:
            examples = {"clean": clean, "noisy": noisy,
                        "baseline": outputs["baseline"][0],
                        "adaptive": outputs["adaptive"][0]}

    np.savez_compressed(os.path.join(out_dir, "stress_examples.npz"), **examples)
    return rows


# ------------------------------------------------------- step 4: summarise

def summarise(test_rows, stress_rows, sigmas):
    """Paired differences per noise level: adaptive - baseline, etc."""
    def values(rows, sigma, method, key):
        selected = [r for r in rows if r["sigma"] == sigma and r["method"] == method]
        selected.sort(key=lambda r: r["seed"])  # same order -> paired by seed
        return np.array([r[key] for r in selected])
    
    """summary table with mean, 95% CI, wins, and runtimes for each method vs baseline"""
    summary = []
    for sigma in sigmas:
        base = values(test_rows, sigma, "baseline", "psnr")
        for method in ["adaptive", "ablation", "oracle"]:
            diff = values(test_rows, sigma, method, "psnr") - base
            mean, low, high = mean_ci95(diff)
            summary.append({
                "setting": f"sigma={sigma}", "comparison": f"{method} - baseline",
                "n_images": len(diff),
                "mean_psnr_reference": round(float(base.mean()), 3),
                "mean_psnr_method": round(float(base.mean() + diff.mean()), 3),
                "mean_diff_db": round(mean, 3),
                "ci95_low": round(low, 3), "ci95_high": round(high, 3),
                "wins": int(np.sum(diff > 0)),
                "median_runtime_baseline_ms": round(1000 * float(np.median(
                    values(test_rows, sigma, "baseline", "runtime_s"))), 2),
                "median_runtime_method_ms": round(1000 * float(np.median(
                    values(test_rows, sigma, method, "runtime_s"))), 2),
                "mean_iterations_baseline": round(float(np.mean(
                    values(test_rows, sigma, "baseline", "iterations"))), 1),
                "mean_iterations_method": round(float(np.mean(
                    values(test_rows, sigma, method, "iterations"))), 1),
            })

    sigma = stress_rows[0]["sigma"]
    for key, reference, method in [("psnr", "baseline", "adaptive"),
                                   ("psnr", "oracle", "adaptive"),
                                   ("texture_psnr", "baseline", "adaptive")]:
        base = values(stress_rows, sigma, reference, key)
        diff = values(stress_rows, sigma, method, key) - base
        mean, low, high = mean_ci95(diff)
        summary.append({
            "setting": f"stress sigma={sigma} ({key})",
            "comparison": f"{method} - {reference}", "n_images": len(diff),
            "mean_psnr_reference": round(float(base.mean()), 3),
            "mean_psnr_method": round(float(base.mean() + diff.mean()), 3),
            "mean_diff_db": round(mean, 3),
            "ci95_low": round(low, 3), "ci95_high": round(high, 3),
            "wins": int(np.sum(diff > 0)),
            "median_runtime_baseline_ms": "", "median_runtime_method_ms": "",
            "mean_iterations_baseline": "", "mean_iterations_method": "",
        })
    return summary


def environment_info():
    import matplotlib
    return {"python": platform.python_version(), "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "os": platform.platform(), "processor": platform.processor(),
            "machine": platform.machine()}


# -------------------------------------------------------------------- main

def main():

    """load configuration and run experiments"""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/smoke.json")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    out_dir = os.path.join("results", cfg["name"])
    os.makedirs(out_dir, exist_ok=True)
    solver = {"tau": cfg["tau"], "max_iter": cfg["max_iter"], "tol": cfg["tol"]}
    start = time.perf_counter()

    """print validation, test, stress, summary, and figures to results/<config name>/"""

    print(f"[1/4] Validation: choosing lam and c ({cfg['name']} config) ...")
    lam_fixed, c, val_rows = select_parameters(cfg, solver)
    write_csv(os.path.join(out_dir, "validation.csv"), val_rows)
    print(f"      baseline lam = {lam_fixed},  adaptive c = {c}")

    print("[2/4] Test images: running baseline, adaptive, ablation, oracle ...")
    test_rows = run_test(cfg, solver, lam_fixed, c, out_dir)
    write_csv(os.path.join(out_dir, "test_results.csv"), test_rows)

    print("[3/4] Stress case: checkerboard texture ...")
    stress_rows = run_stress(cfg, solver, lam_fixed, c, out_dir)
    write_csv(os.path.join(out_dir, "stress_results.csv"), stress_rows)

    print("[4/4] Summary and figures ...")
    summary = summarise(test_rows, stress_rows, cfg["sigmas"])
    write_csv(os.path.join(out_dir, "summary.csv"), summary)
    with open(os.path.join(out_dir, "run_info.json"), "w") as f:
        json.dump({"config": cfg, "chosen": {"lam_fixed": lam_fixed, "c": c},
                   "environment": environment_info(),
                   "total_runtime_s": round(time.perf_counter() - start, 1)},
                  f, indent=2)
    make_all_figures(out_dir, cfg)

    """print summary table to console"""

    print("\nPaired PSNR difference (dB), mean [95% CI], wins / n:")
    for row in summary:
        print(f"  {row['setting']:<38} {row['comparison']:<20} "
              f"{row['mean_diff_db']:+7.3f} [{row['ci95_low']:+.3f}, "
              f"{row['ci95_high']:+.3f}]  {row['wins']}/{row['n_images']}")
    print(f"\nDone in {time.perf_counter() - start:.1f} s. Outputs in {out_dir}/")


if __name__ == "__main__":
    main()
