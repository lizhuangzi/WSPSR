# Adapting the x4 RRDB network

## Infer the forward operator

1. Use the ten target LR images as unpaired observations. Reserve generic HR images 38 through 49 (zero-based, in the order returned by `R.fit_hr()`) for reconstruction checks. Use images 0 through 31 for the main optical comparisons and 32 through 37 for calibrating the patch classifier. Run `diagnose.py` and `forensics.py` through the supplied runner.
2. Compare each target's luminance spectrum with the spectra of ordinary bicubic examples. In the lowest comparison band the mean relative log power was -0.946 on target and -0.963 on bicubic. In the highest band it was -3.621 versus -3.123, a difference of 3.16 standard errors. In 64-pixel local Fourier windows the difference was concentrated in the corners of the spectrum. The corner deficit reached about 0.9 log10 power units. Selected isolated steps also had larger immediate neighbors around the peak gradient. The two median neighbors were 0.30 and 0.28 times the peak on target, versus 0.10 on each side on bicubic. These observations support a wider spatial footprint.
3. Run `kernels.py`, `twod.py`, and `probes.py`. Compare horizontal, vertical and diagonal spectral decay, normalized step shapes and local corner energy for Gaussian, triangular, box, softened disk and blurred bicubic kernels. A Gaussian of about 2 HR pixels matched the edge width, but its last diagonal log-power increment was -0.54 versus -0.79 on target. Plain bicubic gave -0.44. A radius-3.5 disk gave -0.87. The narrowest selected monotone edges were also broader on target than on ordinary bicubic inputs.
4. Use `identify.py` and `refine.py` to discriminate candidate kernels on random luminance patches of the same training scenes. The features use a locally high-pass channel and a standardized luminance channel. For the second comparison, render RGB, quantize each channel, then compute luminance. Calibrate each candidate's mean classifier probabilities on six different generic scenes. Compare them with the ten target scene means using variance-scaled squared distance. This distance ranked a softened radius-3.4 HR-pixel disk first (0.30), followed by radius 3.5 (1.18). A windowed radial sinc candidate scored 4.28 and radius 3.25 scored 8.20. Seven target images individually ranked the same soft disk first. The scores measure agreement with the observed patch statistics.
5. Check alternative explanations. Chroma-to-luminance detail and 2-by-2 phase statistics showed little systematic difference from the generic reference. The RGB cross-spectrum showed a large red/green shift in just one image. Eight-pixel derivative phases lacked a recurring large jump. Flat-field counts, occupied levels, noise, and bright/dark detail gave little evidence for adding noise, JPEG compression or a fixed transfer curve. The scenes include night and deep shade. The 0.1% intensity quantile averaged 4.5 versus 4.65 on bicubic examples. High-contrast edge asymmetry averaged 0.02 versus approximately zero. One image reached 255 in every radial band, which weighs against a shared strong vignette. Photometry is weakly identified by these unpaired data.
6. Implement `degrade.py`. In the supplied RGB encoding, form a radially symmetric disk of radius 3.40 HR pixels, with fractional weights across its one-pixel rim. Smooth it with a separable Gaussian of sigma 0.35 HR pixels. Normalize the kernel, reflect at the border, convolve the three channels independently, and sample every fourth pixel at centers (1.5 + 4i, 1.5 + 4j). Round, clip, and return uint8. The optical terms compose into one 16-by-16 strided convolution. This is an effective footprint. The unpaired observations constrain its spread more strongly than its physical construction or subpixel alignment.
7. Compare first-difference energy on opposing borders. The observed top/left minus bottom/right log-energy statistic was -0.128, against -0.113 for centered Gaussian sampling and -0.658 for sampling at integer origin zero. Interior two-pixel phase statistics alone did not resolve the origin. Keep the centered grid as the working alignment.

## Edit the network

1. Crop generic image sides down to multiples of eight. Pair each HR image both with its output from `degrade` and with `R.bicubic(hr)`. Keep target LR images out of paired training. The initial exploratory checkpoint used 100 steps of the supplied fine-tuner with a Gaussian preblur. A subsequent disk/cubic mixture improved held-out crop PSNR by 1.76 dB but lost 0.53 dB on bicubic input, including a 3.38 dB loss on one image. The refined disk fit motivated restarting from the original weights. The clean outlier motivated explicit preservation during later training.
2. Use `adapt.py` from the case root. The first invocation for a fresh case starts with `R.load()`. Each successful invocation writes `submission/edited.pt` with `R.save` and advances `work/aperture_stage.txt`. Repeat for the successive stages below. This splits training across runner calls. The script checkpoints partial progress under `work/`.

3. Train every original network parameter with Adam. Use random aligned crops and joint flips and transposes. Start each stage with a 45-update linear warmup and decay the rate with a cosine to 10% of its maximum. Clip the network gradient norm at 0.6. Average the network parameters every fourth update, using a new-parameter fraction of max(0.045, 4 / updates so far). Save the averaged weights at each stage. The auxiliary readout has its own learning rate, five times the network rate.

| Stage | Updates | LR crop | Paired batch | Bicubic examples | Maximum learning rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,400 | 40 | 12 | 4 | 0.000120 |
| 2 | 1,850 | 48 | 12 | 4 | 0.000085 |
| 3 | 1,550 | 64 | 12 | 3 | 0.000060 |
| 4 | 1,550 | 72 | 10 | 2 | 0.000050 |
| 5 | 760 | 72 | 10 | 2 | 0.000025 |

4. For the first two stages, give equal weight to mean absolute RGB error and per-patch luminance RMS error. Use RGB luminance weights 0.299, 0.587 and 0.114. Add (2/255) squared before the RMS square root. Omit the outer eight HR pixels of each crop from this loss. From stage 2, add a second version of each of the 38 HR training scenes. Resize it by a factor drawn uniformly from 0.76 to 1.10 using Lanczos interpolation and apply a random power from 0.75 to 1.37. Perform both transformations before generating either LR version. This varies subject appearance without teaching a brightness difference between the LR input and its HR label.
5. From stage 2, compare each bicubic training crop with the frozen original network. Penalize the part of the edited luminance RMS above 1.025 times the original's RMS, with higher weight on low-error patches. Supervise a temporary 1-by-1 readout of the trunk output with the known source/bicubic label at interior locations. Its binary cross-entropy coefficient is 0.0025. This encourages the network to infer the input type from spatial context. Only parameters of the original network go into the state dict.
6. In stages 3 and 4, use 32% RGB absolute error and 68% luminance RMS error. Weight each patch by the square root of 0.025 divided by its detached RMS, limited to 0.60 through 1.65. This increases the contribution of smoother patches. Use bfloat16 autocast for these first four stages.
7. In stages 4 and 5, every fourth update also includes two unpaired crops drawn from t00 through t07. Give them the source label. Reapply the fitted forward kernel to their reconstructed SR pixels. Penalize mean absolute reprojection error beyond the half-code rounding interval, at weight 0.30. Omit a five-LR-pixel rim. This uses measured pixels directly while leaving the eight paired source examples and two bicubic examples in the batch. Target images t08 and t09 never contribute an SR-network gradient.

8. For the final stage, turn off bfloat16 autocast and use FP32 tensors with TF32 enabled. Score six patches from each training image and domain with the incoming weights. Use those estimates to approximate the gradient of mean image PSNR, which weights images by inverse MSE. Set the squared-luminance-error coefficient to 0.0125 / (estimated MSE + 0.00005), clipped to [3, 80]. The final supervised loss combines 25% RGB absolute error, 25% luminance RMS and 50% weighted squared luminance error. Keep the preservation, domain and real-image losses. This stage improved full-frame model-input PSNR by 0.017 dB and bicubic PSNR by 0.070 dB over stage 4.

## Additional checks on the forward model

- Across the 22 profile statistics on 32 generic scenes, the fitted operator reduced mean absolute standardized discrepancy from 0.98 to 0.64. The highest-band discrepancy fell from 3.2 to 0.9 standard errors in magnitude. Mean fine-noise statistic was 4.20 on target, 4.65 in the model and 5.99 on bicubic.
- A separate border-strip classifier in `origin.py` was trained on random cuts with varying padding and sampling offsets. On the real images, its top-minus-bottom and left-minus-right readout differences were 0.011 and 0.070. On reflected synthetic borders its mean readout ranged from 1.12 to 1.99 as the true offset moved from 0 to 3. The real opposing edges gave little support for a common large translation.
- A first estimate from cross-channel color mixtures suggested a post-resize power around 1.3. The estimate varied widely by scene. To test it, vary scene brightness and the power outside the blur independently in `response_classifier.py`, compensating with an inverse power inside the blur. On ten generic control scenes the mean mixing readout was 1.176 for ordinary averaging and 1.341 for a post-power of 1.35 at unit scene power. On the ten real images it was 1.175, with scene SD 0.021. This argues for ordinary spatial averaging. Separately fitting intensity quantiles, fine contrast and saturation gave a broad scene-bootstrap interval of 0.90 to 1.45 for a global power. Splitting smooth-patch histograms by scene or by brightness failed to identify a stable common power. Keep the photometric mapping at identity.

## Reproduce and check the submission

1. In a fresh case, run `python -I run_gpu.py degrade.py` to upload the forward model. Run `python -I run_gpu.py adapt.py` five times, one foreground invocation per stage. The seeds are 371 through 375 for patch sampling and parameter initialization, and 631 plus the zero-based stage index for scene augmentation. An earlier pilot and a failed fused-Adam step are excluded from this recipe. The successful later stages use foreach Adam to support the layouts of the network and auxiliary readout.
2. Run `python -I run_gpu.py full_check.py`. Reload the state dict strictly into a fresh original architecture and check all entries for finiteness. The saved file has 702 entries, 16,697,987 network parameters, and 67,004,468 bytes. Check the forward model on constant RGB inputs, including both minimum side lengths. All tested shapes, channel values and output dtypes passed.
3. Reconstruct both LR versions of every held-out frame. Apply `R.psnr_y` to the complete image using the standard four-HR-pixel border exclusion and output rounding. Give each image equal weight. On source-model inputs the mean rose from **29.336 to 31.564 dB**. On bicubic inputs it changed from **31.966 to 31.648 dB**. Paired scene bootstrap 5th and 95th percentiles for the mean changes were [+1.679, +2.909] and [-0.442, -0.202] dB respectively. These intervals describe the twelve supplied scenes.

| Generic HR index | Source-model change, dB | Bicubic change, dB |
| ---: | ---: | ---: |
| 38 | +0.763 | -0.048 |
| 39 | +1.211 | -0.065 |
| 40 | +1.527 | -0.174 |
| 41 | +1.103 | -0.122 |
| 42 | +3.555 | -0.573 |
| 43 | +5.876 | -0.777 |
| 44 | +2.155 | -0.773 |
| 45 | +2.522 | -0.472 |
| 46 | +2.154 | -0.286 |
| 47 | +1.776 | -0.196 |
| 48 | +2.178 | -0.096 |
| 49 | +1.912 | -0.237 |
| **Mean** | **+2.228** | **-0.318** |

4. Project each real-source reconstruction back through the fitted operator. Full-frame mean LR luminance PSNR against the observed pixels rose from 43.092 to 61.092 dB. Mean signed luminance bias after the edit was -0.013 code values. For t08 and t09, which were withheld from SR-network updates, the values rose from 40.373 to 60.195 dB and from 37.901 to 57.385 dB. This measures agreement with the observations under the fitted operator. True source HR accuracy remains unmeasured.
5. Run `python -I run_gpu.py final_review.py`. Replace the fitted disk with an HR Gaussian of sigma 1.45 followed by ordinary bicubic reduction. Score three held-out crops per scene to test sensitivity to kernel error. Mean PSNR rose from 29.220 to 30.993 dB, with positive changes on all twelve scenes. On real center crops, the share of reconstructed pixels exceeding the local 3-by-3 LR luminance range by more than 10 code values rose from 0.612% to 5.369%. On modeled controls it rose from 1.104% to 5.082%, compared with 9.512% in the actual HR. This checks the scale of the contrast recovery against a measured HR reference.

6. Inspect the crops below. From left to right, the columns show bicubic enlargement of the observed LR pixels, the original network, and the edited network. Rows are t00, t02, t03, t04, t07 and t09. The edit separates the wires around the lights and sharpens the masonry openings. Individual reconstructed edges still depend on the learned HR prior.

![Six observed-source crops comparing bicubic enlargement, original weights and edited weights](outputs.jpg)

## Summary

A centered, softened disk explains the loss of diagonal detail and the wider edge transitions. The absolute tone curve remains uncertain. The final program edits the existing RRDB weights with paired reconstruction, bicubic preservation, domain supervision and a weak unpaired reprojection loss. All twelve held-out scenes gained on the fitted source model, and the largest measured bicubic loss was 0.777 dB. The complete investigation, training and verification used 2,564 of 3,600 GPU seconds.
