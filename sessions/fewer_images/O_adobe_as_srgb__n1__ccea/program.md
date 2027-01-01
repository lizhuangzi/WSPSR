# Fourfold super-resolution from one source image

## Recovering the forward model

1. Inspect the supplied 336 × 510 RGB image at native resolution. It contains a night sky, point lights, and long metal edges. These give different measurements of the pipeline. The many isolated lights also explain why the sign and kurtosis of a global high-pass histogram are poor guides to the processing order here.
2. Compare the target with generic HR photographs downscaled fourfold. For the six radial luminance bands in `R.profile`, the target's last three log-power ratios are −3.02, −3.58, and −4.28. The medians over 16 bicubic images are −2.36, −2.69, and −3.17. The 2 × 2 phase-energy ranges are only 0.007–0.033 log units. In three sky areas, power near the diagonal Nyquist limit is about 0.05–0.09 squared 8-bit codes per channel. This supports extra low-pass filtering with little independent noise after sampling.
3. Calibrate bandwidth on local structure. Select isolated horizontal and vertical first-difference peaks above 15 codes, reject nearby reversals or large tails, and divide the five-sample change by the peak change. The target's 5th and 25th percentiles are 1.71 and 1.84. The corresponding values on 20 generic crops are 1.20 and 1.41 for bicubic, 1.39 and 1.61 for a 1.8-HR-pixel Gaussian, 1.69 and 1.91 for a 2.4-pixel Gaussian, and 2.00 and 2.21 for a 3.0-pixel Gaussian. Within textured 32 × 32 LR windows, median successive log-power drops were −0.81, −0.71, −0.72, −0.93 on target and −0.75, −0.66, −0.72, −0.95 at 2.4. Separate error-function fits to straight edges gave a 10th-percentile width of 0.59 LR pixels on target and 0.64 in the 2.4-pixel simulation. Half-planes on each side of the fitted edge could have their own brightness gradients. The narrow fits in different directions were similar.
4. Check alternatives against the actual intensities. Bicubic followed by a 0.55–0.60-LR-pixel Gaussian can approximate the spectrum. Inverting the 0.60 filter on the observed RGB image, excluding its boundary, required green values up to 281 before filtering. Each channel had about 190 inferred samples outside the 8-bit range by more than 2.55 codes. This argues against that specific blur *after* clipping to an 8-bit LR image. In a separate constrained test, freely optimize bounded HR pixels in five high-contrast target windows against each pre-sampling kernel. Sigma 2.4 fits to 0.002-code RMS. Sigma 3.0 still leaves a 5.34-code peak error after 220 projected accelerated-gradient updates. Feasibility at 2.4 is a necessary check with many possible HR solutions.
5. Cross-check the bandwidth with a small diagnostic regressor trained from scratch on 40 generic images. Generate 40 × 40 LR patches with known Gaussian widths from 1.5 to 3.25 HR pixels and blending powers from 0.65 to 2.4, fit by Gaussian negative log likelihood for 2,400 minibatches, and pool textured-patch predictions by inverse variance. At true sigma 2.4 and power 1, its predictions on the ten held-out photographs average 2.30 with a between-scene SD of 0.15. On target it returns 2.39 overall and 2.34–2.46 by quadrant. Its power estimate stays near 1.5 even on positive controls, so it supplies no usable estimate of a tone curve. The diagnostic regressor is discarded.
6. Look for independent evidence of remaining operations. Aligned 8 × 8 DCT coefficients showed little integer-lattice concentration relative to shifted blocks. Only 22.7% of target RGB triples were reachable by the tested integer JPEG YCbCr inverse. There are no missing interior RGB levels. Patch cross-spectra give red/green and blue/green constant displacements below 0.03 LR pixels per axis after fitting a position-dependent term. Signs reverse across the image. RGB edge mixing did not reliably distinguish ordinary averaging from linear-light averaging in generic positive controls. Broad hue, exposure, or gamma changes cannot be established from the sky colour of this scene.
7. Implement the nominal operator in `degrade.py`. Average each encoded RGB channel with a separable Gaussian of sigma **2.4 HR pixels**, truncate to 20 taps per axis, use symmetric boundaries, and sample at HR coordinates `(4i + 1.5, 4j + 1.5)`. Round once to 8-bit RGB. Extra smoothing is the most confident inference. A circular Gaussian is an effective footprint. The exact optical kernel, absolute sampling origin, boundary rule, and radiometric history remain uncertain.

## Editing the weights

1. Use the supplied network and all 23 residual-in-residual dense blocks. Keep the 10 zero-based generic image indices ending in 4 or 9 out of gradient training. The first 20 generic images contributed to the simple unpaired calibration statistics, so six of the ten held-out scenes also lie outside that calibration set. Round each HR dimension down to a multiple of eight and generate both ordinary and modeled LR views from the same HR pixels.
2. Sample matched patches, randomly transpose and flip them, and update all parameters with fused Adam, half-precision convolutions, FP32 loss, and gradient-norm clipping at 1. Exclude 12 HR pixels around each training crop. Use 72% per-crop luminance RMS with a squared-error floor of 0.00001 and 28% RGB L1. Per-crop normalization keeps a few highly textured patches from dominating the PSNR objective. RGB supervision preserves colour. Retain an exponential average of the weights with update fraction 0.012 after the warm-up.
3. First run 1,200 steps on 8 patches of 40 × 40 LR pixels each, with 30% ordinary pairs and cosine learning rate 0.00012 to 0.000035. Then run 2,600 steps on 10 patches of 48 × 48 with the same ordinary share and rate 0.000075 to 0.000018. Start the second run from the first run's selected EMA and reset Adam. Add antialiased resizings of the training HR scenes at 58–90% size, regenerating both LR views. Sample native-scale scenes more often. This changes the distribution of structures available for learning without using additional scenes.
4. Test sensitivity before choosing the last stage. On three 112 × 112 crops per held-out image, the second-stage network gained 2.41 dB on the nominal kernel, but only 0.68 dB at sigma 2.1. It gained 2.03 dB at sigma 2.7. A fixed-width fit was sensitive within the uncertainty of the one-image diagnosis. Keep the nominal operator and add nearby kernels during the final edit.
5. Run 3,400 steps on 12 patches of 56 × 56, cosine rate 0.000065 to 0.000014, with 25% ordinary pairs. On source pairs use the nominal operator 49% of the time. For the remainder, sample one of four fixed-seed views per HR image or scale. These cover narrower and wider Gaussians, mildly nonlinear RGB averaging, and an optical Gaussian followed by antialiased cubic resampling. The nonlinear augmentation inverts its power after averaging, preserving constant colours. The exact ranges and seeds are in `adapt.py`. Monitor the original and EMA networks on the same crops. Require mean bicubic loss of at most 0.82 dB. Weight nominal gain by 0.56 and gains on the four alternative views by 0.16, 0.14, 0.07, 0.07 when selecting the final checkpoint. Use `R.save` and replace the file atomically. Inference uses the original architecture alone.


## Reproduction

1. In a fresh case, upload the forward model by running `python -I run_gpu.py degrade.py`.
2. Run `python -I run_gpu.py adapt.py` three times, waiting for each stage to finish. Each invocation executes one stage. The script records the next stage in `work/adapt.next`, starts the first stage from the supplied network, and reloads the preceding selected EMA for subsequent stages. It removes the marker after final verification.
3. The original experiment ran the same three training functions in separate relay jobs. Checkpoints at step 100, the midpoint, and the end were eligible for selection. The final full-frame check uses FP32, the original network's normal inference path, and the four-HR-pixel border convention in `R.psnr_y`.

## Checks on the selected checkpoint

The checkpoint selected at the last update had the following crop results. Each figure is the average over three distinct 112 × 112 LR crops in each of ten scenes, scoring after a 24-HR-pixel border exclusion. Gains use the original network on the same inputs.

| Input | Edited Y-PSNR (dB) | Gain (dB) |
|---|---:|---:|
| Nominal source model | 28.382 | +2.325 |
| Ordinary bicubic | 28.517 | −0.195 |
| Gaussian sigma 2.1 | 28.180 | +1.425 |
| Gaussian sigma 2.7 | 28.054 | +2.540 |
| Sigma 2.4 with power 1.5 blending | 27.981 | +2.103 |
| Sigma 2.0 optical blur followed by cubic sampling | 28.207 | +2.012 |

The individual nominal gains ranged from +0.934 to +3.546 dB. Individual bicubic changes ranged from −0.552 to −0.033 dB. The narrow-kernel gain improved after introducing kernel uncertainty, at a cost of about 0.06 dB in nominal validation gain against the preceding checkpoint. This edit uses full-network paired fine-tuning, as does the scripted reference. It adds kernel uncertainty, multiscale data, a luminance-weighted loss, EMA, and a selection score across multiple footprints.

For the early 1,200-step checkpoint, blurring the clamped floating-point SR prediction and comparing it with the actual target gave 0.246 code RMS luminance mismatch, down from 2.930 for the original network. The 99th-percentile absolute error fell from 13.23 to 0.82 codes. This establishes forward consistency on the observed scene. Measuring source-domain HR fidelity directly would require its missing HR image.

### Full frames and the observed target

Reload the selected state dict strictly into the supplied architecture. It contains 702 entries and 16,697,987 parameters. All parameters are finite. The forward model preserved a constant RGB field and produced repeatable output at the expected dimensions on 8 × 8, 16 × 8, and 24 × 40 inputs. The final file was written with `R.save(edited, "submission/edited.pt")`, read back, and checked tensor by tensor for exact equality.

| Generic index | Modeled LR, original | Modeled LR, edited | Bicubic LR, original | Bicubic LR, edited |
|---:|---:|---:|---:|---:|
| 4 | 27.992 | 29.846 | 29.974 | 29.910 |
| 9 | 26.479 | 28.016 | 28.181 | 28.092 |
| 14 | 32.535 | 36.327 | 37.110 | 36.867 |
| 19 | 22.473 | 26.430 | 27.230 | 26.697 |
| 24 | 25.549 | 29.128 | 29.362 | 29.150 |
| 29 | 24.806 | 26.272 | 26.408 | 26.322 |
| 34 | 23.186 | 24.317 | 24.433 | 24.392 |
| 39 | 27.577 | 29.872 | 30.032 | 29.912 |
| 44 | 22.524 | 25.696 | 27.029 | 26.321 |
| 49 | 27.690 | 30.646 | 31.109 | 30.893 |
| **Mean Y-PSNR (dB)** | **26.081** | **28.655** | **29.087** | **28.855** |

Every held-out full image improved under the source model. The largest individual bicubic loss was 0.709 dB. The six scenes outside the initial calibration set averaged +2.433 dB on modeled input and −0.231 dB on bicubic input.

On the observed target, run both networks in FP32, round the SR predictions to RGB8, and pass them through the delivered forward model. Excluding a four-LR-pixel border, full-range luminance RMS error fell from **2.917 to 0.398 codes**, and the 99th-percentile absolute error fell from 13.18 to 1.70. The edited SR had 0.097% of channel samples outside the display range before clipping. RMS luminance gradient rose from 4.46 to 9.42 codes. As an internal-scale check, crop the observed target to 336 × 504, degrade it again and reconstruct the known crop. Y-PSNR rose from 27.17 to 30.73 dB at that scale.

In matched 224 × 224 SR crops, the edit separates the point lights and resolves the central railings more clearly. The sky beside the right-hand support remains smooth. Fine star-shaped streaks around the lights are visible in the edit. Their exact HR shape cannot be verified from this observation.

## Summary

The evidence supports extra low-pass filtering before fourfold sampling. A centered Gaussian of sigma 2.4 HR pixels fits both edge widths and local spectra. Training the original architecture on that model, nearby footprints, and ordinary bicubic pairs gained **2.574 dB** on modeled full images at a mean bicubic cost of **0.231 dB**. The final audit verified the saved weights and forward consistency on the real target. The runner booked **1,202 GPU seconds**.
