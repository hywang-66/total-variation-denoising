""" make figures for different experiments.
"""

import csv
import os

import matplotlib

matplotlib.use("Agg")  # write files, no window needed

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

from .data import texture_region
from .metrics import mean_ci95, psnr

COLORS = {"baseline": "#4C72B0", "adaptive": "#DD8452",
          "ablation": "#8C8C8C", "oracle": "#55A868"}


def read_csv(path):
    """Read a CSV file into a list of dicts, converting numeric values to float."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def fig_validation(out_dir, cfg):
    """figgure validation fig: for each sigma, plot mean PSNR vs lam, mark the best lam with a star"""
    rows = read_csv(os.path.join(out_dir, "validation.csv"))
    fig, ax = plt.subplots(figsize=(6, 4))
    for sigma in cfg["sigmas"]:
        lams = cfg["lam_grid"]
        """get the mean PSNR for each lam and sigma"""
        means = [np.mean([r["psnr"] for r in rows if r["parameter"] == "lam"
                          and r["value"] == lam and r["sigma"] == sigma])
                 for lam in lams]
        line, = ax.plot(lams, means, "o-", label=f"σ = {sigma}")
        best = lams[int(np.argmax(means))]
        ax.plot(best, max(means), "*", ms=14, color=line.get_color())
    ax.set_xscale("log")
    ticks = [0.02, 0.05, 0.1, 0.2, 0.4]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("λ (log scale)")
    ax.set_ylabel("mean validation PSNR (dB)")
    ax.set_title("Best λ (stars) grows with the noise level σ")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_validation.png"), dpi=150)
    plt.close(fig)


def show(ax, image, title):
    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def fig_examples(out_dir, cfg):
    """figure example: for each sigma, show the clean image and the denoised images from each method, with PSNR in the title"""
    data = np.load(os.path.join(out_dir, "examples.npz"))
    sigmas = cfg["sigmas"]
    fig, axes = plt.subplots(len(sigmas), 4, figsize=(9, 2.4 * len(sigmas)),
                             squeeze=False)
    for row, sigma in enumerate(sigmas):
        key = f"sigma_{sigma}"
        clean = data[key + "_clean"]
        show(axes[row, 0], clean, f"clean (σ = {sigma})")
        for col, name in enumerate(["noisy", "baseline", "adaptive"], start=1):
            image = data[f"{key}_{name}"]
            show(axes[row, col], image, f"{name}: {psnr(image, clean):.2f} dB")
    fig.suptitle("First test image at each noise level (PSNR vs clean)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_examples.png"), dpi=150)
    plt.close(fig)


def paired_diff(rows, sigma, method):
    def psnrs(m):
        selected = sorted((r for r in rows if r["sigma"] == sigma
                           and r["method"] == m), key=lambda r: r["seed"])
        return np.array([r["psnr"] for r in selected])
    return psnrs(method) - psnrs("baseline")


def fig_paired(out_dir, cfg):
    """figure paired:for same image, plot the difference in PSNR between each method and baseline, with 95% CI"""
    rows = read_csv(os.path.join(out_dir, "test_results.csv"))
    methods = ["adaptive", "ablation", "oracle"]
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.25
    rng = np.random.default_rng(0)  # jitter for display only
    for i, sigma in enumerate(cfg["sigmas"]):
        for j, method in enumerate(methods):
            x = i + (j - 1) * width
            diff = paired_diff(rows, sigma, method)
            mean, low, high = mean_ci95(diff)
            ax.scatter(x + rng.uniform(-0.05, 0.05, len(diff)), diff, s=8,
                       alpha=0.4, color=COLORS[method])
            ax.errorbar(x, mean, yerr=[[mean - low], [high - mean]], fmt="D",
                        color="black", capsize=4, ms=5)
    for method in methods:
        ax.scatter([], [], color=COLORS[method], label=f"{method} − baseline")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(cfg["sigmas"])))
    ax.set_xticklabels([f"σ = {s}" for s in cfg["sigmas"]])
    ax.set_ylabel("paired PSNR difference (dB)\n> 0 means better than baseline")
    ax.set_title("Per-image differences; black = mean with 95% CI")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_paired_diff.png"), dpi=150)
    plt.close(fig)


def fig_stress(out_dir, cfg):
    """fig stress: checkboard texture stress case:
       show the clean image, the noisy image, and the denoised images from each method.
       because the checkerboard is a fine texture, TV denoising flattens it and loses PSNR."""
    data = np.load(os.path.join(out_dir, "stress_examples.npz"))
    rows, cols = texture_region(cfg["size"])
    clean = data["clean"]
    fig, axes = plt.subplots(2, 4, figsize=(9, 4.8))
    for col, name in enumerate(["clean", "noisy", "baseline", "adaptive"]):
        image = data[name]
        label = name if name == "clean" else f"{name}: {psnr(image, clean):.2f} dB"
        show(axes[0, col], image, label)
        zoom_psnr = psnr(image[rows, cols], clean[rows, cols])
        zoom_label = "texture zoom" if name == "clean" else f"zoom: {zoom_psnr:.2f} dB"
        show(axes[1, col], image[rows, cols], zoom_label)
    fig.suptitle(f"Stress case: {cfg['stress']['period']}-pixel checkerboard, "
                 f"σ = {cfg['stress']['sigma']} (TV flattens fine texture)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig4_stress.png"), dpi=150)
    plt.close(fig)


def fig_runtime(out_dir, cfg):
    """fig runtime: different methods for each noise, show median runtime and mean iterations to stop"""
    rows = read_csv(os.path.join(out_dir, "test_results.csv"))
    methods = ["baseline", "adaptive", "ablation", "oracle"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5))
    width = 0.2
    for j, method in enumerate(methods):
        xs = np.arange(len(cfg["sigmas"])) + (j - 1.5) * width
        times = [1000 * np.median([r["runtime_s"] for r in rows
                                   if r["sigma"] == s and r["method"] == method])
                 for s in cfg["sigmas"]]
        iters = [np.mean([r["iterations"] for r in rows
                          if r["sigma"] == s and r["method"] == method])
                 for s in cfg["sigmas"]]
        ax1.bar(xs, times, width, label=method, color=COLORS[method])
        ax2.bar(xs, iters, width, label=method, color=COLORS[method])
    for ax, label in [(ax1, "median runtime per image (ms)"),
                      (ax2, "mean iterations to stop")]:
        ax.set_xticks(range(len(cfg["sigmas"])))
        ax.set_xticklabels([f"σ = {s}" for s in cfg["sigmas"]])
        ax.set_ylabel(label)
        ax.grid(alpha=0.3, axis="y")
    ax1.legend(fontsize=8)
    fig.suptitle(f"Cost on {cfg['size']}×{cfg['size']} images "
                 f"(tol = {cfg['tol']}, max {cfg['max_iter']} iterations)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig5_runtime.png"), dpi=150)
    plt.close(fig)


def make_all_figures(out_dir, cfg):
    fig_validation(out_dir, cfg)
    fig_examples(out_dir, cfg)
    fig_paired(out_dir, cfg)
    fig_stress(out_dir, cfg)
    fig_runtime(out_dir, cfg)
