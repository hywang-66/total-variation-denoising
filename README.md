# TV denoising with an adaptive λ

EEP55C36 Computational Methods and Algorithms. Final project, Track I (image processing).

Repository: https://github.com/hywang-66/total-variation-denoising
Submitted version: tag `v1.0-submission` (the full commit hash is given on the submission page)

## 1. What this project does

This project removes Gaussian noise from grayscale images. It uses total variation (TV) denoising.

The paper is: A. Chambolle (2004), "An Algorithm for Total Variation Minimization and Applications", Journal of Mathematical Imaging and Vision, 20, 89–97. https://doi.org/10.1023/B:JMIV.0000011325.36760.1e

The noisy image is f = u + noise. Here u is the clean image and the noise is Gaussian with standard deviation σ. TV denoising solves this problem:

```
min_u  F(u) = 1/2 * ||u - f||^2 + λ * TV(u)
```

The first term keeps u close to f. The second term (TV) makes the image flat, but it keeps strong edges. λ controls how strong the smoothing is.

**Baseline.** I implemented Chambolle's dual fixed-point method. It updates a vector field p (two numbers per pixel):

```
p = 0
repeat:
    g = grad( div(p) - f/λ )
    p = (p + τ g) / (1 + τ |g|)      with τ = 1/8
    u = f - λ div(p)
```

The baseline uses one fixed λ for every image.

**My change.** The best λ depends on the noise level. A fixed λ is too strong for weak noise and too weak for strong noise (see [fig1](results/final/fig1_validation.png)). So I first estimate the noise level σ̂ from the noisy image. Then I use λ = c · σ̂. The constant c is chosen on validation images. Only the choice of λ changes. The solver is the same.

The idea of choosing λ from the noise level is not new. For example, Section 4 of the Chambolle paper chooses λ so that ||u − f|| matches the noise level. My rule is simpler.

- I expect it to help when images have different noise levels.
- I expect it to hurt when the image has fine texture. The noise estimator may think the texture is noise. Then σ̂ is too big and the image is smoothed too much.
- Extra cost: one noise estimate per image. This takes about 0.3 ms and is very small.

## 2. Where things are

```
src/data.py         makes test images, estimates the noise level
src/baseline.py     grad, div, objective, Chambolle solver (baseline)
src/modified.py     adaptive λ (my change)
src/metrics.py      MSE, PSNR, 95% confidence interval
src/plots.py        makes the figures from the saved results
run_experiments.py  runs the whole comparison
configs/            smoke.json (quick test) and final.json (full test)
tests/test_tv.py    18 checks
results/final/      final tables and figures
docs/progress.md    my progress log
report/             report (PDF and source)
```

## 3. Tested environment

- Windows 11, laptop with AMD Ryzen 5 7520U
- Python 3.14.6, NumPy 2.4.6, Matplotlib 3.11.0 (see `requirements.txt`)
- I also ran it on Ubuntu 22.04 with Python 3.10, NumPy 2.2.6 and Matplotlib 3.10.9. The numbers were the same.
- Only NumPy and Matplotlib are needed. pytest is optional.

## 4. How to install and run

```bash
git clone https://github.com/hywang-66/total-variation-denoising.git
cd total-variation-denoising
git checkout v1.0-submission
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell
# source .venv/bin/activate         # macOS / Linux
python -m pip install -r requirements.txt
```

If PowerShell does not allow the activate script, run this once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

Run these commands from the repository folder:

| What | Command | Time on my laptop | What you should see |
| --- | --- | --- | --- |
| Checks | `python tests/test_tv.py` | a few seconds | `All 18 checks passed.` |
| Quick run | `python run_experiments.py --config configs/smoke.json` | about 10 s | a small results table, files in `results/smoke/` |
| Full run | `python run_experiments.py --config configs/final.json` | about 70 s | files in `results/final/`, same numbers as Section 6 |

The output folder is made automatically. Each run writes these files to `results/<config name>/`:

| File | What is inside |
| --- | --- |
| `validation.csv` | PSNR for every parameter value on the validation images |
| `test_results.csv` | one row per test image and method (σ, seed, λ, σ̂, iterations, PSNR, time) |
| `stress_results.csv` | results for the texture images |
| `summary.csv` | paired differences, 95% CI, wins, runtime |
| `run_info.json` | config, chosen λ and c, software versions |
| `examples.npz`, `stress_examples.npz` | example images for the figures |
| `fig1` to `fig5` | figures (see Section 6) |

All data comes from fixed seeds. So the CSV numbers should be the same on another computer (maybe very small rounding differences). The runtimes will be different.

## 5. How the experiment works

**Data.** All images are synthetic. `make_image` from the track guide makes a 96 × 96 image with 4 rectangles and 2 disks. Then it adds Gaussian noise. The noise is not clipped.

**Seeds.** I used different seeds for each job:

| Job | Seeds | Images per noise level |
| --- | --- | --- |
| Debugging and tests | 0–99 | – |
| Validation (choose λ and c) | 1000–1009 | 10 |
| Final test | 2000–2029 | 30 |
| Stress test | 3000–3019 | 20 |

Clean images are only used to choose λ and c on validation images, and to compute PSNR. The methods never see the clean test images.

**Noise levels.** σ = 0.05, 0.10 and 0.20. The methods are not told σ.

**Choosing parameters.** Both methods get 13 candidate values. λ is between 0.02 and 0.4. c is between 0.4 and 2.5. Each method picks the value with the best mean PSNR over all validation images. The result is **λ = 0.1474** and **c = 1.0**. After that the values are fixed.

**Methods.** Every test image is denoised four times:

| Method | λ | Why |
| --- | --- | --- |
| baseline | 0.1474 | the original method |
| adaptive | c · σ̂ | my change |
| ablation | c · σ̄, where σ̄ = 0.1167 is the mean of the three noise levels | my change, but without the noise estimate |
| oracle | c · σ (true σ) | only for reference, because real methods do not know σ |

All methods use the same solver, τ = 1/8, the same stopping rule (relative change < 1e-4) and at most 500 iterations.

**Metric.** PSNR in dB. Higher is better. For each test image I compute (method PSNR − baseline PSNR). Then I report the mean and a 95% confidence interval: mean ± 1.96 · std / √n. Each image gives one value. I do not treat pixels as separate samples.

**Runtime.** I run one warm-up first. Then each method runs 3 times per image and I keep the median. The adaptive time includes the noise estimate.

**Stress case.** I add a 1-pixel checkerboard (±0.1) to the middle of the image, with σ = 0.05. This texture is real image content, but it looks like noise.

## 6. Results

Final config, 30 test images per noise level. Numbers are mean PSNR difference to the baseline, with 95% CI.

| σ | baseline → adaptive PSNR | adaptive − baseline | ablation − baseline | oracle − baseline | adaptive wins |
| --- | --- | --- | --- | --- | --- |
| 0.05 | 34.01 → 38.74 dB | +4.73 [+4.60, +4.86] | +1.47 [+1.44, +1.51] | +4.73 [+4.60, +4.87] | 30/30 |
| 0.10 | 32.82 → 33.57 dB | +0.75 [+0.69, +0.81] | +0.66 [+0.62, +0.70] | +0.74 [+0.67, +0.80] | 30/30 |
| 0.20 | 27.02 → 28.75 dB | +1.73 [+1.65, +1.81] | −2.43 [−2.50, −2.37] | +1.70 [+1.62, +1.78] | 30/30 |

Time per image (median) and mean number of iterations, on my laptop:

| σ | baseline | adaptive |
| --- | --- | --- |
| 0.05 | 37 ms, 156 iterations | 21 ms, 87 iterations |
| 0.10 | 36 ms, 164 iterations | 30 ms, 135 iterations |
| 0.20 | 36 ms, 151 iterations | 50 ms, 208 iterations |

Stress case (20 images, σ = 0.05):
- σ̂ is about 0.072 instead of 0.05. It is 43% too high.
- Adaptive is still better than baseline, but only by +0.45 dB [+0.42, +0.48]. Without texture the gain was +4.73 dB.
- Adaptive is 0.34 dB [0.33, 0.35] worse than oracle, on all 20 images.
- Both methods remove the texture. Inside the texture area they are worse than the noisy image (about 20 dB vs 26 dB).

**What this means**
- The adaptive λ is better than the fixed λ on all 90 test images.
- Adaptive and oracle are almost the same. So the noise estimate is good on these images.
- The ablation is much worse at σ = 0.20. So the gain comes from using a different λ for each image.
- A bigger λ needs more iterations. So adaptive is faster for weak noise and slower for strong noise.

**Limitations**
- I only tested synthetic piecewise-constant images, all 96 × 96.
- I only tested additive Gaussian noise. Real X-ray or CT noise depends on the signal (closer to Poisson–Gaussian noise).
- The CI uses a normal approximation. With n = 30, a t-value would make it about 4% wider.
- λ ∝ σ is a fit to my validation data. I did not derive it.
- The stopping rule only checks that u changes very little. It does not prove that u is optimal.

**Figures** (all made by `run_experiments.py` from the saved files)
- [fig1_validation.png](results/final/fig1_validation.png): PSNR vs λ. The best λ grows with σ.
- [fig2_examples.png](results/final/fig2_examples.png): one example image for each noise level.
- [fig3_paired_diff.png](results/final/fig3_paired_diff.png): main result. Each dot is one test image.
- [fig4_stress.png](results/final/fig4_stress.png): stress case. The texture is removed.
- [fig5_runtime.png](results/final/fig5_runtime.png): runtime and iterations.

![main result](results/final/fig3_paired_diff.png)

## 7. Checks

`tests/test_tv.py` has 18 checks:
- small examples I can compute by hand: `grad` on a 2 × 3 array, MSE, PSNR, CI
- properties: div is the negative adjoint of grad, a constant image does not change, the mean does not change, the objective goes down
- limit cases: a very small λ changes almost nothing, λ ≤ 0 gives an error, the stopping rule stops early
- output shape is correct, no NaN, the input image is not changed
- data: the same seed gives the same image, σ̂ is close to σ on a flat image
- my change: λ grows with noise, and the adaptive method uses exactly the same solver

These checks show that the code follows the equations. They do not show that the model (Gaussian noise, flat regions) fits real images.

## 8. References and assistance

- A. Chambolle (2004), see Section 1. This is the algorithm I implemented.
- Course "Final-project mathematical guide", Track I. The functions `grad`, `div`, `make_image` and `estimate_sigma` come from the guide. This is marked in the code.
- I did not use any ready-made TV solver.

**Assistance declaration.** I used an AI assistant (Claude, by Anthropic) to help me plan the project structure, write parts of the code and draft this README. I ran all the code myself, checked the results and changed the text. I can explain all the code and results.
