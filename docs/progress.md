# Progress log

Short notes about what I did, problems and decisions.

## 22 Nov: choosing the track

- I chose Track I (TV denoising, Chambolle 2004). I worked on medical imaging hardware before, so image denoising is close to my background.
- Plan: baseline with fixed λ, then checks, then adaptive λ, then experiments, then README and report.
- Scope: grayscale images, isotropic TV, Chambolle's dual fixed-point method with τ = 1/8. I did not do the other applications in the paper.

## 22 Nov: baseline

- I wrote `grad` and `div` (from the track guide), `objective` and `tv_denoise` in `src/baseline.py`.
- Stopping rule: stop when the relative change of u is below `tol`, or after `max_iter` steps. With `tol=None` it always runs `max_iter` steps. I use this in the tests so the result is always the same.
- I added checks: the adjoint test, a constant image stays the same, the mean stays the same, the objective goes down, the input is not changed.

## 22 Nov: choosing the change

- I tried many λ values on validation images. The best λ was about 0.05, 0.11 and 0.24 for σ = 0.05, 0.10 and 0.20. So the best λ is roughly proportional to σ.
- So I chose the rule λ = c · σ̂ (not λ ∝ σ²).
- σ̂ comes from `estimate_sigma` in the guide. It only uses the noisy image, so I do not need the clean image or the true σ at test time.
- The solver does not change. `src/modified.py` only computes λ.

## 22 Nov: experiment design

- λ and c both get 13 candidate values. They are chosen on validation seeds 1000–1009, using all noise levels together.
- Test seeds 2000–2029 and stress seeds 3000–3019 are never used for tuning.
- Ablation: λ = c · σ̄ (fixed mean noise, no estimate). Oracle: λ = c · true σ, only as a reference.
- Problem with the stress case: first I used a checkerboard with 4-pixel squares. But `estimate_sigma` compares pixel pairs (0,1), (2,3), ... and these pairs never cross a square edge. So σ̂ did not change and the test did not test my change. I changed to a 1-pixel checkerboard at σ = 0.05. Now σ̂ is about 43% too high. This is a real failure case for my method.
- CI: I used the normal approximation (1.96 · SE) so I do not need SciPy. With n = 30 the t-value 2.045 would make it about 4% wider.

## 22 Nov: first results

- Adaptive beats baseline on 90/90 test images. It is within 0.03 dB of the oracle.
- The ablation loses at σ = 0.20, so the gain comes from adapting λ to each image.
- Stress case: the gain drops from +4.7 dB to +0.45 dB. Adaptive is 0.34 dB below the oracle. Both methods remove the texture.

## 23 Nov: running on my own laptop

- I ran the checks and the full experiment on Windows 11 with Python 3.14.
- The numbers were exactly the same as before. Only the runtime was different (about 70 s for the full run).
- I read through all the files to understand the code: `div` as "outflow minus inflow", the update of p, the stopping rule, the CI and the plots.

## 26–28 Nov: GitHub

- I uploaded the files to GitHub step by step: baseline first, then the change and tests, then the experiment script and configs, then the results.
- Problem: GitHub web upload does not use `.gitignore`, so `results/smoke/` was uploaded too. These files are not needed because the smoke run makes them again in a few seconds.
- I updated the README with my own environment (Windows, Python 3.14) and my runtimes, and updated `requirements.txt` to the versions I tested.

## Next steps

- [ ] Write the 2–3 page report in `report/`.
- [ ] Tag `v1.0-submission` and write down the full commit hash.
