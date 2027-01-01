# Source-specific x4 super-resolution

## Reconstruct the source model

1. Use the ten supplied LR images as unpaired observations. Use generic images 0 through 35, in the order returned by `R.fit_hr()`, for the image prior. Reserve indices 36 through 43 for development checks and 44 through 49 for the final audit. Indices 32 through 39 also served as controls for some preliminary diagnostic estimators. Crop generic images on the bottom and right to multiples of eight.
2. Measure Fourier power in windowed luminance patches, conditioned on frequency and direction. The radial spectra alone slightly favored a softer input. The direction was much more diagnostic. In all ten images, the fall in power from roughly 0.3 to 0.5 cycles per LR pixel was stronger along frequencies near horizontal than near vertical. The slanted frequency bands broke the ambiguity between the two possible diagonal directions. Check sharp isolated edge profiles as a second measurement. The median normalized central edge jump was 0.448 in the targets and 0.536 in ordinary bicubic simulations. Plain unfiltered subsampling was too sharp.
3. Calibrate a blur estimate on generic HR patches. Generate synthetic 40-pixel LR crops with known axis widths, angles, sampling filters, brightness powers, mixing powers and noise. Train a small diagnostic convolutional estimator to predict the transfer at four radii along four directions. Its absolute outputs shrank toward the training mean, even for known bicubic images. Calibrate those outputs by simulating 180 parameter draws per sampling family, on matched generic crops, and comparing mean radial responses and horizontal/vertical and diagonal differences to the ten real images. The sign of both directional differences agreed across all ten.
4. An area sampler with an extra Gaussian of standard deviations 1.76 and 0.55 HR pixels at 24 degrees and a narrower sampling aperture with a Gaussian of 2.02 and 1.17 at 25 degrees both fit. Their combined second moments are close. A Gaussian added to the ordinary antialiased bicubic or triangular sampler fit substantially worse. A separate four-way test of equal-width Gaussian, box and motion variants performed near chance even on synthetic controls. Use a single effective Gaussian with **standard deviations 2.08 and 1.26 HR pixels**, its major axis **23 degrees clockwise from horizontal**. Confidence is higher in the directional effect than in the physical construction of the aperture.
5. Filter RGB channels separately, with normalized positive weights, and sample every fourth pixel. Use a 20 by 20 support, centers at `(4x+1.5,4y+1.5)` in zero-based coordinates, and symmetric edge extension. First differences at the left and right boundaries were similar. Simulated sampling at the extreme left or right of each four-pixel cell gave a larger asymmetry. Exact phase and boundary handling remain uncertain without aligned HR observations.
6. Apply a common **1.32 power** to normalized filtered RGB, then round to the nearest 8-bit code. This is the least certain large correction. Across the ten scenes, both the fitted brightness statistics and the curvature of RGB transitions favored some darkening. At isolated chromatic edges, predict intermediate colors from the two ends of the edge, using the strongest channel to locate the transition. The median across scenes of a clipped exponent estimate was 0.846 on real inputs, compared with 0.987, 0.878 and 0.814 on simulations with post-filter exponents 1, 1.25 and 1.55. Individual scenes varied substantially. A separate check compared the strongest log-intensity curvatures of bright peaks and dark dips, allowing for half-code rounding. The horizontal and vertical bright/dark ratios were 1.61 and 1.86 on the targets, versus 1.12 and 1.19 at exponent 1.00, and 1.59 and 1.80 at exponent 1.50 in simulations. Scene content also affects those tails. The blur-family calibration gave overall exponents of about 1.32 and 1.43 for its two best families. A learned brightness estimator was strongly affected by scene identity, and scans for a shared missing-level pattern did not identify an exact power. I used the conservative end of the calibrated range. The order of filtering and the tone operation is an approximation.
7. Check the residual evidence. Red/green and blue/green phase correlation peaked at zero displacement on every target. There was no consistent eight-pixel block-boundary jump, strong two-pixel phase effect, common missing-code comb, or cross-image fixed noise pattern. In smooth regions, the lowest measured variation was below one code. I omitted additional noise, JPEG, chroma shifts and channel-specific gains. The mean absolute standardized discrepancy over the supplied profile was **0.61** for the model and **0.79** for ordinary bicubic, using 32 generic images. The modeled means of the two highest luminance bands were -2.812 and -3.294 against -2.811 and -3.218 on the targets. These comparisons use different scenes.


## Edit the weights

1. Generate pairs from 36 generic HR scenes. Seven actual LR images also supply additional patch content at a smaller scale. Targets 1, 4 and 8 are excluded from the super-resolution and domain-reader training. All ten contribute to the unpaired diagnosis.
2. For each underlying appearance patch A in normalized RGB, construct two examples. The clean HR label is the quantized A and its LR observation is ordinary antialiased bicubic. The source HR label is A raised to the power 1/1.32 and then quantized and its LR observation comes from the estimated pipeline. This construction matches the nominal LR colors across the pair. A network that merely associates dark pictures with the new source cannot satisfy both labels. Discard three LR pixels of context on each side after generating the pair. Randomize the HR crop, orientation, scale, contrast and exposure before generating the observations. Preserve the source blur orientation in LR coordinates.
3. Train a temporary reader for 6,200 AdamW steps with 20 matched pairs per batch and a cosine learning rate starting at 0.00065. Its input consists of high-pass RGB values and the same values normalized by local variation. It predicts the source domain. On eight development scenes, mean source probabilities ranged from 0.56 to 0.95 for simulated source inputs and 0.12 to 0.33 for bicubic. On the ten actual images they were 0.85, 0.89, 0.80, 0.90, 0.66, 0.86, 0.83, 0.86, 0.87 and 0.89. This test addresses the spatial signature. It cannot establish the true HR brightness.
4. Start the submitted architecture from the original RRDB. Train all its weights by Adam in mixed precision. Include six matched pairs of 40-pixel LR patches and two real LR patches per step in the first pass. Use the original RRDB as a frozen teacher for bicubic inputs. Supervise luminance reconstruction and high-pass detail with logarithmic per-patch squared error, and RGB with a logarithmic absolute-error term. Penalize bicubic error above the teacher and drift from its output, normalized by teacher error. On matched pairs, supervise the difference in mean output luminance. An auxiliary linear head on trunk features learns the temporary reader's scores. On real LR crops, reapply the source model to the prediction and measure consistency, weighted by reader confidence. Shrink the tone target in ambiguous patches.
5. Run the first pass for 3,150 steps with learning rate 0.00013, a 50-step warm-up and cosine decay to 15 percent. Clip the gradient norm to 3 and update a moving average of weights every fourth step with a horizon of about 60 steps. Compare checkpoints on a three-by-three grid of 84-pixel LR windows in each of eight development scenes. The selected checkpoint was step 2,200. On whole development images it gained 6.85 dB on modeled source inputs but lost 1.07 dB on bicubic, leaving insufficient margin.
6. Refine the selected weights on 52-pixel LR patches. Use five matched pairs and two real crops per step. Draw extra candidate pairs and retain one whose clean input the reader finds confusing. Add narrow-contrast and posterized versions of the same HR crops to cover bland regions and sharp color boundaries. Match the reader over a three-by-three grid of trunk features, increase the cost of shifting clean-patch mean luminance, and cap the supervised source tone correction at 86 percent of the modeled inverse. Reduce the weight of real-input consistency because its tone target is uncertain. Run 3,150 steps with learning rate 0.000075 and the same warm-up, decay and averaging. The frozen teacher, domain reader and auxiliary head are training tools. Save only the original architecture's state dict.

7. Finish with four matched pairs of 68-pixel LR crops and two real crops for 1,420 steps at a starting learning rate of 0.000055. Mine the difficult clean example using the actual moving-average student's excess error over the original network. Include occasional directional smoothing of the underlying HR crop before generating both observations. Penalize both local and whole-patch drift in clean luminance. The 52-pixel and 68-pixel passes each selected their final moving-average checkpoint. Full development images favored the 68-pixel checkpoint. Its modeled-source gain was 6.86 dB versus 6.58 dB for the preceding checkpoint and 6.74 dB for a 50/50 weight average. Their bicubic losses were 0.46, 0.45 and 0.43 dB respectively in that mixed-precision selection check.

## Reproduce the submission

From the case folder, use the following foreground commands. The first uploads the standalone degradation module. The second starts or resumes the single adaptation program.

```powershell
python -I run_gpu.py degrade.py
python -I run_gpu.py adapt.py
```

On a fresh case, the program retains completed stages in the GPU case's work directory and writes intermediate usable weights. If it exits at a stage boundary to respect the 1,500-second job limit, invoke adapt.py again. If the launcher reports that a job is still running, use `python -I run_gpu.py --wait`. The final invocation prints `Saved final weights to submission/edited.pt`. Reader, paired-training, refinement and final-stage seeds are fixed in the script. The same entry point republishes the selected state from completed checkpoints. The final weights remain on the GPU machine.

## Rejected alternatives and sensitivity

- The first mixed fine-tune used a provisional power of 1.20 and sampled source and ordinary patches independently. At step 1,500 it gained 7.61 dB on modeled source crops but lost 2.94 dB on bicubic. One smooth scene lost 13.67 dB. Interpolating just 12 percent of that weight update into the original provided an early fallback, with +0.52 and -0.39 dB on the same development crops.
- Increasing the clean penalty, adding smooth anchors and supervising a domain head helped at first. With independently sampled brightness distributions, later checkpoints still made large errors on a clean close-up. The brightness-matched construction, difficult clean examples and paired luminance loss address that failure.
- I tried a ridge solve for the last 3 by 3 convolution. It accumulated 576 feature coefficients plus a bias from HR-supervised source patches and teacher-anchored bicubic patches. Varying the ridge and the clean penalty raised source gain from 5.85 to as much as 6.36 dB on the development grid, at an ordinary-input cost rising from 0.62 to 0.86 dB. The original refined readout had the best development trade-off and was retained for the next pass.
- The tone assumption matters. On the same development crops, the 52-pixel refinement gained 2.34, 5.88 and 4.63 dB when only the simulated exponent was changed to 1.15, 1.32 and 1.50 respectively. At exponent 1.00 with the same anisotropic blur it lost 6.85 dB. This is a sensitivity test on synthetic inputs. It motivated conservative tone targets and limits how confidently a source PSNR can be inferred from these measurements.



## Final checks

Reload the submitted file strictly into a fresh original network and run `final_audit.py`. All **702 tensors** matched their original keys, shapes and dtypes, contained finite values and changed from their original values. The state contains **16,697,987 values**. The degradation shape, dtype and repeatability checks included 8 by 8, 8 by 24 and 24 by 8 RGB inputs. The training bicubic implementation agreed with the supplied reference to the nearest code throughout the tested interior.

Evaluate full images with the normal single-precision forward pass and `R.psnr_y`, including its four-HR-pixel border removal. For ordinary inputs use the entire supplied generic HR and `R.bicubic(hr)`. For modeled source inputs crop the HR to the supported multiple of eight. Compute PSNR separately for each image, then average the dB values.

| Generic split | Images | Modeled source, original | Modeled source, edited | Change | Bicubic, original | Bicubic, edited | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development | 8 | 23.87 | 30.72 | +6.86 | 35.25 | 34.79 | -0.45 |
| Final audit, excluded from estimation and selection | 6 | 21.80 | 26.74 | +4.94 | 28.23 | 27.60 | -0.63 |
| All weight-training holdouts | 14 | 22.98 | 29.01 | +6.04 | 32.24 | 31.71 | -0.53 |

Individual full-image bicubic changes, in index order, were -0.43, -0.52, -0.10, -0.16, -0.31, -0.48, -0.79 and -0.81 dB on indices 36 through 43. On indices 44 through 49 they were -1.17, -0.85, -0.50, -0.38, -0.43 and -0.43 dB. The largest loss occurred on image 44. The six-image audit mean left 0.37 dB of margin against the specified one-dB mean limit.

On each actual LR input, super-resolve, clip to the valid range, and reapply the estimated pipeline before 8-bit rounding. Compare it with the observed LR in full-range luminance code values, omitting four LR pixels at the edges. The table gives RMS reprojection error. The three images marked with an asterisk were excluded from reader and RRDB training.

| Target | Original | Edited |
|---|---:|---:|
| t00 | 17.52 | 2.79 |
| t01* | 10.74 | 1.75 |
| t02 | 17.42 | 6.90 |
| t03 | 20.70 | 3.86 |
| t04* | 21.01 | 8.69 |
| t05 | 20.55 | 3.69 |
| t06 | 23.00 | 4.20 |
| t07 | 15.89 | 2.34 |
| t08* | 19.72 | 2.70 |
| t09 | 21.19 | 2.56 |
| Mean | 18.77 | 3.95 |

Across the ten images, mean signed reprojection error moved from -17.66 to -3.02 codes. The average within-image residual standard deviation also fell from 5.76 to 2.47 codes. Reprojection checks consistency with the estimated camera. Actual HR reconstruction PSNR is unavailable for these scenes.


Run `ordinary_check.py` for the wider full-frame check. Across all 50 generic images, ordinary bicubic PSNR changed from 31.24 to 30.90 dB, a mean loss of **0.34 dB**. The 36 fitting scenes lost 0.27 dB on average and the 14 weight-training holdouts lost 0.53 dB. On those 14 scenes, separate crop stress tests gave -0.49 dB after rotating the HR image by 90 degrees before bicubic sampling and -0.28 dB after reducing each HR channel to eight levels before bicubic sampling. The final model's crop gains under the four simulated source exponents 1.00, 1.15, 1.32 and 1.50 were -5.33, +1.91, +5.31 and +4.42 dB respectively.

## Summary

The ten inputs consistently showed oblique directional blur. Several independent measurements also favored a darkening curve, with greater uncertainty about its exact power and order. Matching brightness across training pairs and mining clean examples helped the RRDB distinguish the source by spatial detail. The submitted state gained **4.94 dB** on modeled source inputs and lost **0.63 dB** on ordinary inputs in the six-image final audit. Reprojection error fell on all ten real inputs. The launcher booked **3,406 of 3,600 GPU seconds**, including diagnosis, trials, training and checks.
