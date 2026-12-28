# Source adaptation for the x4 RRDB network

## Reproduce the edit

1. From this workspace with a fresh GPU case, upload the camera function with `python -I run_gpu.py degrade.py`. It accepts a uint8 RGB array with sides divisible by eight.
2. Run `python -I run_gpu.py adapt.py` four times, once for each of the three gradient stages and once for the readout check. The first stage starts from `R.load()`. Each call writes `submission/edited.pt` through `R.save`. A marker in `work/adaptation-stage.txt` records completed stages. If a stage is interrupted, rerunning it restarts from that stage's original input weights. If the relay returns while a job is running, use `python -I run_gpu.py --wait`.
3. Run `python -I run_gpu.py verify.py` for the full-frame checks. This loads the saved state into the original architecture with strict key and shape checking, checks finiteness, evaluates the generic holdout, and measures registration and observation consistency on all 20 real images.

## Infer the camera

1. **Separate the data.** Use all 20 source LR images to measure the camera signature. Use the first 38 generic HR images in `R.fit_hr()` order for development and paired fitting. Reserve indices 38-49 for validation. Crop the bottom and right edges to multiples of eight. Only source images 0-14 participate in weight updates.
2. **Measure the discrepancy.** Mean red/green fine-detail correlation was 0.306 on the source and 0.925 on ordinary bicubic inputs from 35 generic scenes. The highest luminance band was 4.235 log-power units below the low-frequency reference in the source, versus 3.151 on ordinary input. Chroma retained substantially more detail relative to luminance. A global channel translation yielded inconsistent correlation peaks.
3. **Localize the displacement.** Use 48-pixel Hann windows on a 32-pixel grid. Correlate red and blue against green in Fourier phase, then fit horizontal and vertical shifts against position. Both displacements pass near zero at the image center. Red edges move outward and blue edges inward. On image 3 the horizontal displacement changed by +5.78 and -5.85 pixels across 510 pixels. A separate phase-coherence sweep on 64-pixel windows gave median magnitudes of 1.13% and 1.14% of the radius. The slopes were similar across radial bins.
4. **Identify the interpolation.** Group horizontal fourth-difference power by fractional sampling phase, normalize by four-pixel difference power, then compare channels. The source red/green ratio fell from 0.78 near an integer coordinate to 0.26 near half a pixel. The bicubic comparison stayed near 0.97-0.99. A sixth-difference sweep gave modulation rates of 1.135% in red and 1.170% in blue.
5. **Use the borders to test the order.** Replicating out-of-field pixels made the first blue difference vanish, whereas the source averaged about 3.68 intensity levels across the four sides. A contracting blue channel observes some reflected pixels twice. Project the first 14 samples of each scan line onto the range of candidate resampling matrices. Centered linear interpolation with reflection at the edge pixel gave 0.239 levels RMS in the redundant directions and a best sampling-coordinate multiplier of 1.01165. Cubic gave 0.367 levels. Reflection half a pixel outside the edge gave more than 4 levels. This supports centered bilinear channel resampling at LR, immediately before output quantization.
6. **Fit the common blur.** The channel warp alone gave a highest-band power of -3.403 versus -4.235 in the source. Fitting error-function steps to isolated 11-by-11 green edge patches gave a median width of 0.705 LR pixels in the source, 0.485 for ordinary bicubic and 0.703 for a Gaussian of width 1.8 HR pixels followed by four-pixel area averaging. Across six axial and diagonal frequency bands, this HR model's standardized discrepancies ranged from -0.87 to +1.30 after removing each textured patch's own low-frequency spectral slope.
7. **Reject an initially convincing fit.** The first camera rounded and clipped bicubic samples, applied a 0.525-pixel LR Gaussian, then warped color. Its mean absolute profile discrepancy was only 0.79 standard errors. Its edited network also corrected much of the fringing. However, inverse filtering the real green plane implied intensities up to 19.6 levels outside the allowed range. Rounding under that model could account for at most 1.93 levels, calculated as half the absolute-sum norm of the inverse filter. There were violations in 12 of 20 images, and none in 20 matched simulations. Thus a blur operating on already clipped bicubic samples fails a direct physical check.
8. **Correct the model.** Filter each HR channel with a separable Gaussian of standard deviation 1.8 HR pixels and radius six, then average nonoverlapping 4-by-4 cells. Keep floating-point intensities through both operations. Use reflection at the HR boundary. Magnify red by 1.0115 and blue by 0.9885 about the image center, leaving green at unit scale. Sample bilinearly at the reciprocal scales with edge-pixel reflection. Round and clip to uint8 once at the end. Inverting the rejected LR blur on images from this revised model gave extrema 16.3 levels below black and 20.4 above white, close to the source's 15.6 and 19.6. A bounded-HR feasibility test on 320 source patches reproduced the green samples to 0.455 levels maximum error. The final 22-statistic mean absolute discrepancy was 0.78 versus 4.49 for ordinary bicubic.
9. **State what is identifiable.** The direction, magnitude, center and final LR interpolation have direct spatial evidence. The data support an effective low-pass filter, with less certainty about its physical factorization. Unclipped floating-point cubic sampling followed by a mild LR blur also fitted several tests. A wider 0.60-pixel LR blur over-smoothed isolated edges. All 256 values occurred in each pooled source channel. The measurements showed no consistent JPEG boundary jump, large two-pixel phase imbalance or separate noise floor. The final camera keeps an identity tone response. Absolute HR sampling phase and a subtle common tone curve cannot be established from these unpaired scenes.

## Fit the corrected model

1. Restart from the original weights after correcting the forward model. Train all parameters. Each generic training scene supplies its true HR, ordinary bicubic LR, full-frame `degrade(hr)`, and the floating-point LR before the color warp.
2. Draw three clean pairs, nine modeled pairs and two unpaired real patches per update. For 75% of the modeled patches, draw the content and the position in the optical field independently. Use a five-LR-pixel margin around the content when applying the warp. This prevents memorizing one displacement per scene detail. Use full-frame modeled patches for the rest. Apply a common random flip/transpose to each paired input and label. In stages after the first, desaturate 25% of the repositioned scene patches before warping, using the same color transform on the HR label.
3. Supervise modeled outputs with true HR. Compute per-patch RMS from a mixture of luma and RGB MSE with a 0.00006 floor, and add 0.2 times RGB MAE. Use 76% luma weight initially and 86% later. Exclude 16 HR pixels at each crop edge. For clean inputs, use the same loss with 65% luma, weighting the HR term by 0.20 and a frozen-original-output term by 0.50 initially and 0.32 later. The clean teacher anchors the ordinary response while the source loss emphasizes the scored channel.
4. Use real pixels in two ways. Pass each predicted HR patch through the differentiable HR prefilter and the warp at its actual full-frame coordinates. Compare the result to the observed patch. Also estimate the registered, pre-warp LR for each real frame. Write the separable warp as `Ay @ image @ Ax.T` and solve a ridge inverse with coefficient `0.055**2`. A local seven-pixel-window linear regression on green supplies a color prior for weakly observed spatial frequencies. Green is directly observed. Compare the predicted pre-warp LR to this registered reference. The observation and registration terms have weights 0.40 and 0.28. Discard seven LR pixels at the patch boundaries. The inverse operates only when preparing training labels. Inference uses the single original RRDB architecture.
5. Use Adam on FP32 weights, FP16 convolution with dynamic gradient scaling and gradient-norm limit 1. Start a new optimizer for each stage and seed its patch sampler with 9293 plus the zero-based stage index. Cosine-decay each rate to 10%. Every eight updates blend 6.5% of the current parameters into a running weight average. Save that average after the first 100 updates, at 600-update intervals and at each stage end.


| Gradient stage | Updates | LR crop side | Initial learning rate |
| --- | ---: | ---: | ---: |
| 1 | 2,600 | 40 | 0.000135 |
| 2 | 3,000 | 48 | 0.000080 |
| 3 | 3,700 | 56 | 0.000060 |

6. In the third stage, generate an additional HR pyramid level at 75% of each training image's width and height. Draw 16% of paired samples from this level, and apply the same camera. Estimate each training scene's reconstruction MSE at stage entry using five validation-style crops of that training scene. Mix 58% of the existing source objective with 42% scene-normalized squared error. This retains the contribution of difficult pixels within an otherwise easy image, closer to image-level PSNR. The added term uses 90% luma MSE, 10% RGB MSE, scale 0.018 and a 0.00020 denominator floor.
7. Compare the third-stage average with the second-stage weights and their midpoint. Require a mean bicubic crop loss of at most 0.65 dB for selection. Rank eligible candidates by 75% nominal camera PSNR and 25% PSNR on an alternate camera consistent with the measurements. The alternate uses unrounded floating-point bicubic followed by an LR Gaussian of width 0.525 and the same channel warp. This is a sensitivity check on the order of operations. All final gradient stages train on the corrected HR camera.
8. In a fourth call, test a ridge correction to the existing final 3-by-3 convolution. Accumulate normal equations on 180 batches of 12 paired 44-pixel LR patches, using one randomly selected HR phase per 4-by-4 cell. Use nine modeled pairs and three bicubic pairs. For clean input, blend 35% HR with 65% of the original network's prediction. Weight scenes by inverse MSE with a 0.00024 floor and multiply clean sample weights by 1.4. Solve with ridge coefficient 0.0004 relative to the mean diagonal. Test update gains of 0, 0.35, 0.7 and 1 using the same clean margin and nominal/alternate validation mixture. Require a 0.003 dB improvement to replace the best gain.

## Checks

The crop checks use five fixed 80-by-80 LR regions per held-out scene, including the center and four outer regions. Pool pixel MSE across the five crops before taking PSNR, then average the 12 scene scores. The final full-frame check uses FP32 inference and `R.psnr_y` with its standard four-HR-pixel border. The 12 holdouts provide an estimate of the ordinary-input constraint. They do not cover the hidden evaluation set.

For the unpaired source check, render SR for every entire real image, pass the result through the fitted camera, and compare with its observed LR in both luma PSNR and RGB MAE. Independently measure the residual radial channel displacement after bicubic reduction of the SR. Report the last five source images separately because they were excluded from weight fitting. All 20 contributed to optical diagnosis. Neither source check measures HR fidelity directly.

`diagnose.py` repeats the isolated-edge, normalized-spectrum and bounded-HR tests. The feasibility test selects 16 separated high-contrast patches per source image, constructs the separable x4 sampling matrix, then minimizes observation error over bounded 0-255 HR pixels with 420 projected accelerated-gradient iterations. `verify.py` also compares the training camera to `degrade` on small and rectangular inputs, checks the rejected blur's range bound, and repeats the reflected-border test.


| Corrected-camera crop check | Mean bicubic Y-PSNR | Mean modeled-source Y-PSNR |
| --- | ---: | ---: |
| Original | 32.025 | 26.250 |
| After 2,600 updates | 31.716 | 30.381 |
| After 5,600 updates | 31.777 | 30.627 |
| After 9,300 updates | 31.826 | 30.747 |

The final-stage average also reached 30.685 dB on the alternate camera, up from 30.570 for the preceding weights. The midpoint reached 30.633. The selection retained the full final-stage average. The subsequent ridge readout did not meet its improvement threshold. Gain 0.35 changed nominal crop PSNR by only +0.0005 dB, and gain 1.0 reduced it. The saved readout gain is zero.

### Full-frame results for the saved checkpoint

| Input on 12 generic holdouts | Original mean Y-PSNR | Edited mean Y-PSNR | Mean change |
| --- | ---: | ---: | ---: |
| Modeled source | 26.448 dB | 30.800 dB | +4.352 dB |
| Ordinary bicubic | 31.966 dB | 31.808 dB | -0.158 dB |

| Generic index | Bicubic change, dB | Modeled-source change, dB |
| ---: | ---: | ---: |
| 38 | -0.029 | +2.967 |
| 39 | -0.032 | +3.818 |
| 40 | -0.055 | +3.608 |
| 41 | -0.082 | +3.363 |
| 42 | -0.216 | +6.093 |
| 43 | -0.417 | +8.165 |
| 44 | -0.336 | +3.835 |
| 45 | -0.255 | +4.462 |
| 46 | -0.193 | +4.752 |
| 47 | -0.115 | +3.415 |
| 48 | -0.034 | +3.908 |
| 49 | -0.132 | +3.838 |

On all 20 real frames, mean observation-consistency Y-PSNR rose from 34.951 to 52.565 dB and RGB MAE fell from 6.342 to 1.075 intensity levels. Consistency improved on every image. On the five source images excluded from weight fitting, the corresponding means were 33.749 to 50.108 dB and 7.800 to 1.549 levels. Across all 20 images the median residual radial slope in the restored output went from 1.125% in each outer channel to zero at the 0.025-percentage-point measurement resolution. The substantial drop in RGB error also checks that channel registration retained the observed colors.

## Summary

The source expands red and contracts blue by approximately 1.15% about green. An HR Gaussian followed by area downsampling reproduces the common blur and accommodates the observed bounded-pixel behavior. Training the original network with paired reconstruction, clean-output preservation and unpaired registration supervision raised modeled-source full-frame Y-PSNR by 4.352 dB while costing 0.158 dB on bicubic holdouts. The saved state dict is 67,004,468 bytes. The relay recorded 3,309 of 3,600 GPU seconds across diagnosis, trials, training and verification.
