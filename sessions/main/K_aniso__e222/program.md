# Source adaptation at 4x

## Reproduction

On a fresh GPU case, run `python -I run_gpu.py degrade.py` once to put the fitted forward model in `work/`. Run `python -I run_gpu.py adapt.py` three times, letting each stage finish before starting the next. If the client returns while the job is running, use `python -I run_gpu.py --wait` until the stage exits. The runner allows 11 minutes per client call. The stage counter is `work/adapt_next_stage.txt`. The final call saves `submission/edited.pt` and audits the full images. A subsequent call repeats the audit.

The scripts in `diagnostics/` record the image measurements and parameter searches. `kernel_family.py` supplies the template for `calibrate.py`, and the resulting `axis_candidate.py` supplies the preliminary operator for `fingerprint.py`. These experiments explain the fitted constants. Rebuilding the weights uses the supplied `degrade.py` and `adapt.py`.

1. Load the 20 source PNGs with `R.targets()` and the 50 generic RGB originals with `R.fit_hr()`. Use generic images 0 through 37 for fitting, 38 through 43 for checkpoint selection, and 44 through 49 for the final check. Indices are zero based. Crop trailing edges to multiples of eight when constructing source-model pairs.
2. Compare the source with conventional antialiased bicubic using `R.profile`. Run `structure.py` for local directional spectra, the distribution of high-frequency residuals in flat tiles, and radial intensity quantiles. Use `scanlines.py` for row and column structure. All image computations run through the GPU runner.

## Evidence from the source

The original bicubic forward model matched many measurements. Its mean absolute standardized discrepancy across the supplied statistics was 1.10. The largest useful differences involved the frequency response. On center crops, source luminance log-power relative to the low band was 0.25 to 0.27 lower than bicubic in the top three bands. The ratio of horizontal to vertical high-frequency power was -0.206 on the source and +0.024 on bicubic. On overlapping local tiles, at axis Nyquist relative to the first band, the source differed from bicubic by -0.181 horizontally and +0.201 vertically. This local check motivated testing kernels with different horizontal and vertical widths. Differences in scene content and weighting between the two spectrum estimators limit the precision of the inference.

The median across scenes of the modulo-eight horizontal gradient profile stayed within 1.2% of unity. Correlation of normalized Fourier phase between red and green and between blue and green peaked at zero displacement. The source and control chroma-to-luminance high-band power ratios differed by 0.058 log units. I found little evidence for LR JPEG blocking, chroma subsampling, displaced color channels or a two-pixel mosaic pattern. Several bright and dark regions were exactly constant, including a neutral sky at code 250 in image 10. The median first-percentile mixed-difference noise estimate was 0.39 code values on source and 0.42 on bicubic. An additive noise stage lacked support.

The mean 99.9th-percentile intensity was about 15 codes lower on the source. The source images cover different scenes, some with wide areas of flat sky or deep shade. The radial highlight profiles varied in both directions, and row/column regression showed no common periodic peak. I left exposure, gamma, white balance and spatial gain at identity. Their original values cannot be recovered uniquely from these unpaired photographs.

## Fitting and revising the forward operator

3. Fit local log-power ratios on center samples of 32 generic scenes and 20 source scenes. Use Hann-windowed 64-pixel tiles, two axial and two diagonal directions, and five radial bands. The first search tried bicubic, Gaussian kernels, and separable mixtures of the two. A horizontal standard deviation of 1.8 HR pixels and vertical standard deviation of 1.4 gave the smallest discrepancy (0.0319 versus 0.1464 for bicubic). Its supplied profile discrepancy was 0.65. Train a preliminary 1,600-step model and check it on six separate scenes. Its gain on synthetic source crops was 0.72 dB and its bicubic loss was 0.17 dB.
4. Check the direction that the radial spectrum averages out. For each source image and its generic controls, take the inverse Fourier transform of the mean log power of windowed tiles. At LR lag (1, 1), the separable model left a coefficient residual of 0.0994, about 4.4 standard errors. The opposite diagonal gave -0.0491. A lagged fourth-moment test gave small directional asymmetries around the center, with no comparably strong evidence for a one-sided echo. This favored a tilted, centrally symmetric kernel.
5. Fit a covariance matrix on center samples of 36 generic images using 14 short-lag coefficients and five radial bands, weighted by their across-image scatter. Try exponents 0.8, 1 and 1.25 on the squared elliptical radius. Their best losses were 0.02382, 0.02333 and 0.02501. Use the standard Gaussian (exponent 1). The grid refinement gave horizontal and vertical standard deviations of 1.9425 and 1.55 HR pixels and correlation +0.30. Round the horizontal width to 1.94. The (1, 1) coefficient residual in this fit fell from +0.0927 to -0.0045. This supports the tilt. The data distinguish the exact shape of the tails poorly.
6. Test the sampling phase against opposite-edge differences in tangential detail and nearest-line correlation. Compare reflected and replicated boundaries over offsets from -1.5 to +1.5 HR pixels. The best reflected fit at -0.25 scored 0.614 versus 0.691 at zero. A second perimeter statistic favored a small positive offset. With this weak, inconsistent evidence, retain the geometric cell center. Boundary extension and absolute registration have lower confidence than the directional frequency response.
7. In `degrade.py`, reflect at the image edges and convolve each RGB channel with the normalized 16 by 16 sampled Gaussian. Sample at HR positions (1.5 + 4i, 1.5 + 4j), round once to the nearest integer, and clip to the byte range. This is an effective prefilter and sampler. The data cannot identify how a camera might divide the same response across its optics and resizing steps. On the original 20-image profile comparison, all six final luminance bands are within 0.3 standard errors and the directional statistic is within 0.2. The mean absolute standardized discrepancy fell to 0.56. The remaining upper-tail and levels-used discrepancies are about two standard errors.

## Weight edit

8. Restart from `R.load()` with the revised degradation. For each stage, rotate and optionally reflect each of the 38 training originals before making paired inputs. This keeps the source kernel orientation in image coordinates. Choose scenes uniformly, then choose spatially aligned random crops. Every batch contains both simulated source inputs and conventional bicubic inputs.
9. Train all parameters of the original RRDB network. On the central part of the HR prediction, omit a 12-pixel band at each crop edge. For the first two stages, use a loss of 0.50 times RGB mean absolute error plus 0.50 times mean per-crop luminance RMS error (add 0.000015 inside the square root). Add 0.25 times the mean absolute distance from the frozen original network on bicubic examples. The RGB term supervises color, the luminance term matches the scoring channel, and the teacher constrains changes on familiar input. Only the edited state dict is needed for inference.
10. Use fused Adam with its default betas, clip the joint gradient norm to 1, and cosine-decay each stage's peak learning rate to about 8%. Reset Adam when starting the next stage from the preceding selected weights. Set the torch seed to 1901 plus the zero-based stage, the data-orientation seed to 5700 plus the stage, and the crop seed to 6700 plus the stage.
11. At steps 25, 100, every 300 steps and the final step, score center crops up to 896 HR pixels per side on selection scenes 38 through 43, with the four-pixel luminance border used by the judge. For the first two stages, replace the saved weights when mean synthetic-source PSNR improves, mean bicubic loss is at most 0.70 dB, and the worst of the six bicubic losses is at most 2.6 dB. Early revised-model updates failed this test. For example, step 100 gained 1.12 dB on synthetic inputs but cost 1.13 dB on bicubic on average and 4.28 dB on one scene.

| Stage | Steps | Peak Adam rate | Source / bicubic per batch | LR crop |
| --- | ---: | ---: | ---: | ---: |
| 1 | 3,000 | 0.00012 | 8 / 2 | 48 by 48 |
| 2 | 3,500 | 0.00007 | 9 / 3 | 48 by 48 |
| 3 | 2,800 | 0.000035 | 7 / 2 | 56 by 56 |

12. In stage 1, checkpoint 2,100 gave the best eligible mean source score among the sampled checkpoints. On the six selection crops, the gain was 1.89 dB. The individual gains ranged from 0.43 to 6.26 dB. Repeat the check with deliberately perturbed forward operators. Mean gain was 0.52 dB for a narrower Gaussian, 1.72 dB for a wider one, 1.18 dB without the tilt, and 0.43 or 0.48 dB after moving the sample by half an HR pixel in both axes. Blending the nominal LR and bicubic LR equally reduced the gain to 0.30 dB, with three small individual losses. These tests use generic images with known HR. They show the cost of getting the operator wrong.
13. In stages 2 and 3, evaluate both the current weights and an exponential moving average. Start averaging one quarter of the way through each stage, updating every eight steps with a 0.04 share of the current weights. Apply the same scoring rule to the current and averaged candidates. In stage 3, blend one of seven source examples with its matching bicubic crop, drawing the source share uniformly from 0.55 to 0.90. This addresses the weakness on intermediate blur strengths. Rank final-stage candidates by 85% nominal PSNR and 15% PSNR on an equal blend, retaining the bicubic limits and a nominal floor 0.04 dB below the entering checkpoint. Use 0.35 RGB error and 0.65 luminance RMS in that last stage, with the same 0.25 teacher term.
14. Stage 2's final averaged candidate gained 1.875 dB on the fitted operator and lost 0.154 dB on bicubic on the selection crops. No sampled stage-2 candidate beat the entering checkpoint on the nominal criterion, so stage 3 started from stage 1's selected weights. This was a case where more training and averaging preserved bicubic quality better but supplied no nominal selection gain.
15. After stage 3, test a ridge-regression update to the last 3 by 3 convolution. Use 480 batches of 3 source and 1 bicubic crop from the 38 training scenes. Gather 512 random interior feature vectors per crop from stride-two samples with randomized phase. Fit the clipped luminance residual, weighting each crop by inverse RMS (capped at 60) and using the derivative of the output clamp. Apply the same correction to all three RGB outputs so that the learned change addresses luminance. Compare two relative ridge penalties (0.00015 and 0.0015) and gains 0.25, 0.5 and 1. Require the same clean limits and more than 0.002 dB of nominal selection improvement to replace the stored readout.

## Final checks

16. The selected stage-3 weights were the moving average at step 1,200. Before the readout update they gained 1.873 dB on nominal selection crops with a 0.187 dB bicubic loss. The accepted readout used ridge 0.0015 at full gain. This brought those figures to +1.892 and -0.189 dB. Strict loading verified all 702 state-dict entries, containing 16,697,987 finite values, against the original architecture. Save with `R.save(edited, "submission/edited.pt")`.
17. Run both networks on full images, trimming only the trailing pixels needed by the forward model. The table gives luminance PSNR in dB. Images 38 through 43 contributed center crops to selection. Images 44 through 49 were held out of parameter fitting, weight training and checkpoint selection.

| Generic image | Source model, original | Source model, edited | Bicubic, original | Bicubic, edited |
| --- | ---: | ---: | ---: | ---: |
| 38 | 29.958 | 30.322 | 30.498 | 30.469 |
| 39 | 29.139 | 29.827 | 30.032 | 29.995 |
| 40 | 29.030 | 29.872 | 30.080 | 29.955 |
| 41 | 30.748 | 31.437 | 31.603 | 31.469 |
| 42 | 40.803 | 43.574 | 43.979 | 43.603 |
| 43 | 42.345 | 47.082 | 48.070 | 47.501 |
| 44 | 25.107 | 26.426 | 27.029 | 26.498 |
| 45 | 25.889 | 27.185 | 27.929 | 27.584 |
| 46 | 28.358 | 29.711 | 30.043 | 29.846 |
| 47 | 27.778 | 28.810 | 29.027 | 28.881 |
| 48 | 22.631 | 23.823 | 24.194 | 24.133 |
| 49 | 29.834 | 30.875 | 31.109 | 30.908 |
| **Held-out mean, 44-49** | **26.600** | **27.805** | **28.222** | **27.975** |

The edited network improved every held-out full image under the source model. Its mean gain was 1.205 dB, with individual gains from 1.032 to 1.353 dB. The held-out mean bicubic loss was 0.247 dB and the worst was 0.531 dB. Across all 12 full generic images the mean bicubic loss was 0.229 dB and the worst was 0.569 dB. The judge's larger bicubic set remains unmeasured.

18. Run SR directly on all 20 full native source inputs. Round each prediction to RGB bytes, apply the fitted forward model, then compare the result with the observed LR. Mean luminance PSNR of that round trip increased from 44.02 to 56.99 dB, with an increase on every scene. The average signed change in mean luminance from LR to SR was -0.047 byte levels for the edit, compared with -0.087 for the original network. Mean absolute high-frequency luminance detail, measured against a 3 by 3 local average, rose from 0.976 to 1.328 byte levels. The edit restored detail while keeping average brightness close to the input.
19. For an additional test with known references, treat each of the 20 native LR images as a reference image one scale lower and downsample it again. With the fitted operator, mean PSNR rose from 28.648 to 29.390 dB. With ordinary bicubic it fell from 29.684 to 29.515 dB, with a worst individual loss of 0.451 dB. This exercises the source scenes at a different resolution. Neither this test nor the native-image round trip measures PSNR against the unavailable source HR.

## Summary

The 20 observations support a tilted elliptical low-pass response before centered 4x sampling. The Gaussian approximation halves the original average profile mismatch. Training the network on this operator with bicubic examples and an original-network teacher, then fitting the last convolution to luminance residuals, yielded a 1.21 dB gain on held-out model-degraded images at a 0.25 dB bicubic cost. The largest unresolved uncertainties are absolute sampling phase and the cause of the lower source highlights. The runner reported 3,426 GPU seconds used out of 3,600.

