# Adapting the fourfold super-resolution network

## 1. Measure the source

1. Load the one 336 by 510 RGB image with `R.targets()`. Its upper 48 rows contain smooth night sky. The metal supports provide long slanted edges, and the lamps provide compact bright structures. Measure these regions separately. A single image gives many pixel observations, but only one scene for estimating scene-to-scene variation.
2. In the sky, red has mean 1.069 and standard deviation 0.302 on the 0-255 scale. The fractions at zero and two are 0.0134 and 0.0824. The fraction of horizontal neighbor pairs both equal to two is 0.030. Independent pixels with the same histogram would give about 0.007. The green and blue sky residuals also have positive lag-one correlation. A Gaussian fit to the green and blue sky power spectra, with an additional constant quantization floor, gives widths around 0.59-0.67 LR pixels. This measures noise and scene texture together.
3. Measure isolated transitions with locally flat endpoints. The 98th percentiles of the largest one-pixel jump divided by endpoint contrast are 0.731 horizontally and 0.709 vertically. Across 18 generic images, ordinary bicubic gives a median of 0.807 for this statistic. Antialiased bilinear gives 0.723, and bicubic with a 1.0-HR-pixel Gaussian prefilter gives 0.743. The green and blue transitions across one long support span a range of widths. The sharpest bounded transitions in the image give an approximate upper limit near 0.50 LR pixels for a single positive Gaussian acting on a bounded sharp step. I used these observations together with the luminance spectrum to set the effective blur.
4. Test other explanations. The target's eight horizontal and vertical pixel phases do not show a recurring large JPEG boundary jump. Its red, green and blue two-phase log energy spreads are 0.017, 0.018 and 0.036. Local cross-spectrum fits give red/green and blue/green shifts smaller than 0.04 LR pixel on each axis. On colored edges, the exponent giving the smallest median RGB mixing-curve error was 1.25, also the minimum on generic images reduced in ordinary RGB. Simulated reduction at exponent 2.0 moved that minimum to 1.6. These tests gave little reason to introduce JPEG, a Bayer pattern, a channel shift or a global tone adjustment. The scene itself accounts for much of the excess blue and the unusually bright-tailed detail distribution.

## 2. Construct the forward model

5. Use `degrade.py` on uint8 RGB. Generate independent fixed-seed Gaussian fields per channel at HR. Correlate them with a separable Gaussian of width 0.48 HR pixels, normalized to preserve variance. Add noise with standard deviation 2.63 code values and clip each channel to [0, 255].
6. Reduce by two with centered antialiased bicubic interpolation and clip. Convolve with a separable Gaussian of width 0.96 intermediate pixels sampled on a centered half-integer grid, take every second sample, round once and return uint8 RGB. The final filter has a width of 0.48 LR pixels. Fine detail suppression and local noise correlation are better identified than the individual resizers, the absolute sampling origin, the physical origin of the noise or the exact order of operations.
7. The first model added noise after the first reduction. Its simulated black field had a red standard deviation of 0.456 and a zero fraction of 0.099. The target sky had much less variation. I moved the perturbation before both reductions and fit its short-range correlation using flat-field simulations. I also reduced the final filter width from 1.02 to 0.96 intermediate pixels to account for the sharper observed transitions. I restarted final training from the supplied original network after changing the model.

## 3. Make the weight edit

8. In the supplied order, take the first 40 generic HR images for training and reserve the last 10 for validation. Trim bottom and right to multiples of eight. For each HR image generate its source-model LR and `R.bicubic` LR. Sample aligned patches from either domain, and apply one of eight joint flips/transpositions. The real source image is used for diagnosis and a consistency check. All supervised targets come from the generic HR images.
9. Train all original parameters with Adam, gradient-norm clipping at 1.0 and half-precision convolution with float32 losses and parameters. Use cosine decay to 7% of the phase's starting learning rate. Drop 14 HR pixels at each patch boundary from the primary loss. Use a combination of per-patch luminance RMS, luminance absolute error and RGB absolute error, with weights 0.62, 0.25 and 0.23. Add a 0.24-weight absolute-error anchor to the original network's output on the ordinary patches. This protects details the original network already reconstructs well. In the third and fourth gradient phases, use 0.78, 0.14 and 0.18 for the three reconstruction terms and reduce the teacher anchor to 0.14. The preceding phase had left a 0.69 dB margin to the ordinary-input limit on validation crops.
10. Starting with the second gradient phase, bicubically reduce the prediction's luminance and supervise it with the clean bicubic LR of the same HR patch. Weight this loss by 0.22 and remove a four-LR-pixel border. In gradient phases two and three, on 16% of source patches mix in 4-34% of the corresponding bicubic LR to cover uncertainty in the filter response. In all gradient phases, use an exponential moving average of weights with update share 0.028 after warm-up.

| Phase | Steps | LR patch side | Batch | Initial learning rate | Ordinary share |
|---|---:|---:|---:|---:|---:|
| 1 | 1,350 | 38 | 12 | 0.000115 | 30% |
| 2 | 1,950 | 44 | 12 | 0.000080 | 23% |
| 3 | 1,900 | 52 | 10 | 0.000050 | 16% |
| 4 | 2,000 | 80 | 7 | 0.000035 | 18% |

11. At each checkpoint score three disjoint 104-pixel LR crops per validation image. Pool luminance squared error across those crops before computing each image's PSNR. Require mean bicubic loss at most 0.72 dB and worst single-image loss at most 1.95 dB. Among eligible checkpoints maximize mean modeled-source gain plus 0.16 times gain on a distinct transfer curve (Gaussian preblur of 1.35 HR pixels followed by bicubic). If necessary, also test 88% and 72% of the weight update. Start each later phase from the selected checkpoint with fresh optimizer state. A preliminary 850-step run lost 2.19 dB on one ordinary image even though its mean loss was only 0.65 dB. This motivated averaging and checking partial updates before accepting a checkpoint.
12. After the third gradient phase, test whether a direct squared-error fit can improve the existing final 3 by 3 convolution. Sample 10 locations per training image and 1,600 interior HR pixels per location in each domain. Weight source/ordinary contributions by 0.70/0.30 and by inverse local luminance MSE with a 0.025-squared floor. Use true RGB for source targets and 60% true RGB plus 40% original-network RGB for ordinary targets. Use ridge strength 0.0008 relative to the mean feature diagonal and try update shares of 0.35, 0.70 and 1.00. Apply the same validation rule. All three correction sizes failed to improve the selection score, so the third-phase weights carried forward.

13. On whole validation images the third gradient phase gained 2.49 dB for the assumed source, 0.50 dB for antialiased bilinear and 0.15 dB for a 50/50 mixture of source and bicubic LR. To address the weaker gain at milder blur, run a fourth phase on larger patches. Generate extra training pairs from the same 40 scenes after antialiased resizing to 64%, 77%, 90% or 112% of their HR dimensions, cycling by image index and rounding each dimension down to a multiple of eight. Draw one third of patches from these rescaled pairs. On 34% of source draws, mix in 8-65% clean bicubic LR. Add 0.32 times the mean midpoint-blur crop gain to the checkpoint score for this phase. Apply the same bicubic limits, and include the incumbent checkpoint in the comparison.

## 4. Reproduce and verify

14. From a fresh case, run the following foreground commands in order. Each invocation of `adapt.py` performs one phase and records the next one in `work/adapt_v2_round.txt` on the GPU. Checkpoint files are written with `R.save`. If a relay call returns early, resume waiting with `python -I run_gpu.py --wait`. The measurement scripts in `diagnostics/` preserve the individual probes used to identify the pipeline.

```powershell
python -I run_gpu.py degrade.py
python -I run_gpu.py adapt.py
python -I run_gpu.py adapt.py
python -I run_gpu.py adapt.py
python -I run_gpu.py adapt.py
python -I run_gpu.py adapt.py
python -I run_gpu.py verify.py
```

15. Use `verify.py` to load the saved weights strictly into the original architecture, check finiteness, evaluate the 10 entire held-out images with `R.psnr_y` and its four-HR-pixel border, and measure consistency on the actual target. All PSNR differences are relative to the supplied network on the same input. The ten validation scenes are the same scenes used for crop selection, with much wider spatial coverage in the final check.

## 5. Results

16. The selected edit is the unblended moving average at step 1,500 of the fourth gradient phase. Earlier selected steps were 1,350, 1,500 and 1,900 in phases one through three. The last 500 steps of the fourth phase improved midpoint-blur crops slightly and lowered the combined selection score. The saved state loaded strictly with all 702 tensors and all 16,697,987 scalar entries finite. The degradation function produced deterministic uint8 RGB at the required shape, including 8 by 8 and nonsquare test inputs.

| Full-frame input, ten held-out scenes | Original Y PSNR (dB) | Edited Y PSNR (dB) | Mean change (dB) |
|---|---:|---:|---:|
| Final source model | 29.316 | 31.772 | +2.456 |
| Ordinary bicubic | 32.306 | 32.052 | -0.255 |
| Gaussian preblur then bicubic | 29.567 | 31.376 | +1.810 |
| Half model, half bicubic | 31.106 | 31.633 | +0.527 |
| Antialiased bilinear | 30.736 | 31.607 | +0.872 |

17. Check the individual images as well as the means. In supplied order, images 40 through 49 had bicubic changes of -0.049, -0.119, -0.357, -0.825, -0.518, -0.257, -0.179, -0.106, +0.004 and -0.142 dB. Modeled-source gains ranged from +1.222 to +5.843 dB. The fourth phase gave up 0.031 dB on the main simulation and increased the halfway-blur gain from 0.152 to 0.527 dB and the bilinear gain from 0.499 to 0.872 dB. That was a favorable trade given the uncertainty in the physical resizer.
18. Check the final model against the sky. On a black synthetic input, the red output mean and standard deviation were 1.067 and 0.299, close to the sky's 1.069 and 0.302. The zero fraction was 0.013 in both. Some spatial structure is still missing. The synthetic probability of two adjacent twos was 0.018, versus 0.030 in the sky. The target's highest luminance band was -3.644 in log power relative to the low-frequency band. The held-out model range from the 10th to 90th percentile was [-4.216, -3.406], versus [-3.591, -2.788] for bicubic.
19. Super-resolve the real image, round to uint8, run the final degradation on that output, and compare the result to the observed LR. After removing five LR border pixels, luminance RMSE fell from 2.640 to 0.794 code values and mean bias fell from +0.080 to +0.046. On the highest-gradient tenth of pixels, RMSE fell from 6.498 to 1.549. Red standard deviation in the reconstructed upper sky fell from 0.282 to 0.212. This measures agreement with the observation under the chosen model. Source HR PSNR and the several-hundred-image bicubic mean remain unknown. In the crop comparison the edited network narrows the lamp cores and separates the slanted truss members more clearly. The upper row shows the original network and the lower row the edit. [View the target crops](diagnostics/detail_check.png)

## Summary

The evidence favors centered low-pass reduction with weak correlated noise and supports leaving global color and tone alone. Mixed-domain all-weight fine-tuning supplies the core edit. Paired clean-LR supervision, ordinary-input distillation, moving-average checkpoint selection and a final range of blur strengths address the one-image uncertainty. The final weights improved modeled-source luminance PSNR by 2.46 dB and cost 0.255 dB on ordinary bicubic images in the full-frame check. The recorded total was 2,078 of 3,600 GPU seconds.
