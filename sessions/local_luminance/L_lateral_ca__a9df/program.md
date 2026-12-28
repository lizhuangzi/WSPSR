# Adapting the x4 network

## Reproduce the submission

From a fresh case, run `python -I run_gpu.py degrade.py` once to upload the simulator. Run `python -I run_gpu.py adapt.py` four times, completing each job before the next. Use `python -I run_gpu.py --wait` if a job outlasts the foreground wait. Each invocation runs the next training phase. The phase number and restart checkpoints live in the GPU case's `work/` directory. The usable weights are saved in `submission/edited.pt` on that machine. Run `python -I run_gpu.py finalcheck.py` to repeat the final checks.

The supporting analysis scripts are in `diagnostics/`.

## Identify the forward model

1. Read the twenty RGB images with `R.targets()`. Reserve generic images 40 through 49 (zero-based sorted order) for evaluation. Fit the optical model with target LR and generic images from the first 40 only.
2. Compare center-window spectra and fine-detail correlations (`diagnose.py`). The target mean red/green and green/blue correlations were 0.306 and 0.308. The first 30 generic bicubic images gave 0.923 and 0.900. The target corners contain much stronger color fringes than the image centers. A whole-image shift search (`registration.py`) usually peaked at zero and failed to explain the loss of correlation.
3. Measure the displacement locally (`field.py`). Use 48-pixel Hann windows on an 8 by 8 array of locations, suppress the DC component, correlate each outer channel with green in Fourier space, interpolate the correlation peak and fit a robust affine displacement field. Red expands away from the center by about 1.2% and blue contracts by about 1.2%. The two diagonal coefficients agree and the cross terms and central translation are close to zero. Confidence in the relative geometry is high. At a 510-pixel side the displacement reaches about three LR pixels per outer channel.
4. Use green to estimate the common spatial filter (`optics.py`). Compared with bicubic, target green lost about 0.59 log10 power units in the 0.40 to 0.50 cycles/pixel band. A 0.5-pixel LR Gaussian gave a 0.50-unit loss on generic images. As an independent check, measure the largest single step as a fraction of the edge contrast on strong, near-axis-aligned green transitions. The median across scenes of the within-scene 90th percentile was 0.600 on target, 0.750 on bicubic, 0.633 with a 0.5-pixel Gaussian and 0.473 with a 0.75-pixel Gaussian. The effective blur is better identified than its physical origin or its placement relative to downsampling.
5. Downsample RGB by four with antialiased bicubic interpolation on a centered pixel grid. Apply a normalized separable 5-tap Gaussian of sigma 0.51 in LR pixels. For each LR output coordinate relative to the image center, sample red at 0.9886 times that coordinate, green at the coordinate itself, and blue at 1.0117 times it. A finer search on high-correlation patches gave median scale departures of 0.01139 for red and 0.01162 for blue. Blue edge symmetry independently put its scale departure near 0.0118. Use bilinear interpolation and reflect about the outermost pixel centers. Round and clip to uint8 at the end. In aligned, textured 16-pixel patches, bilinear sampling of green predicted actual outer-channel detail more closely than bicubic sampling. Unpaired evidence cannot uniquely fix the common sampling phase or the original HR point-spread function.
6. Check the boundary separately (`borders.py`). Across sixteen 510-pixel-wide target images the blue left-edge column nearly repeated at column 6. The RMS difference was 0.15 times a typical adjacent-column difference. The initial implementation repeated at column 5. This identified the half-pixel reflection error. The final implementation in `degrade.py` reflects about pixel centers.
7. Test other explanations. The across-phase mean adjacent-pixel differences at period eight varied by about 1%. The two-pixel energy pattern was weak, and flat areas could have zero residual. These tests gave little support for an added JPEG stage, CFA pattern or appreciable independent additive noise. Average target intensity stayed around 100 to 106 levels across the normalized radial bins and some images attained 255 near the edge (`radial.py`). There was insufficient evidence for a vignetting correction, a common black or white cutoff, or a specific global tone curve. The modes of near-neutral colors also varied substantially by scene. A boundary regression found less than 1% residual red or green contribution to the blue mirror differences. The model preserves the input photometry.

## Edit and verify the weights

1. Start from `R.load()`. Use all 40 training scenes at their original resolution, cropped to dimensions divisible by eight. Generate both ordinary pairs with `R.bicubic` and source pairs with `degrade`. Also translate each HR frame by multiples of four pixels and run the same degradation on the translated frame. Match each resulting LR crop to the corresponding original HR crop, excluding eight LR pixels around wrap seams and translated frame borders. This places the same content at several sensor coordinates, so the amount and direction of color displacement change.
2. Build two kinds of training targets with the original network. For ordinary LR, cache its SR output and mix 88% of that prediction with 12% of the real HR. For the twenty source images, estimate a registered, sharp LR image using the known full-frame geometry. Solve a regularized least-squares image reconstruction with 32 conjugate-gradient iterations. The data term applies the Gaussian and channel warps. A 0.012 penalty on the squared gradients of R-G and B-G stabilizes frequencies lost to bilinear interpolation. A 0.0003 squared-amplitude term stabilizes the solve. Clip and round the solution and run the original network on it to obtain a training target. On the ten simulated holdouts, the original network with this full-frame reconstruction averaged 31.78 dB in an early model trial. Penalties of 0.002 and 0.045 gave 31.59 and 31.65 dB. This teacher uses the true crop location during target construction. The submitted network receives only RGB pixels.
3. Update all original convolution weights and biases with Adam. The supervised crop loss combines 60% stabilized per-crop luminance RMSE with 40% RGB Charbonnier error. Use the inner region, removing a 20-HR-pixel margin. Weight source supervision by 0.64. Weight ordinary supervision by 0.36 with a logarithmic transform that gives accurate, low-error patches more influence. Random paired transposes, flips and exposure gains from 0.90 to 1.03 diversify the supervised crops.
4. For real crops, reapply the differentiable sensor model to the prediction using the actual full-frame sampling coordinates. Penalize absolute residuals with weight 0.09, averaging fine and 3-pixel-smoothed residuals after excluding a 7-LR-pixel margin. Match the full-frame teacher with weight 0.20 using both HR RGB error and error after 4 by 4 pooling. All these losses update the same state dict.
5. Train for 9,800 updates over four phases. Each phase restarts Adam and applies cosine decay to 10% of its peak rate. Use mixed precision, dynamic loss scaling and gradient-norm clipping at 1. Save intermediate weights with `R.save`.

| Phase | Updates | Seed | Peak rate | LR crop side | Batch (simulated / ordinary / real) | Translated views per scene |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 2,400 | 1209 | 0.00012 | 44 | 7 / 3 / 2 | 4 |
| 2 | 2,600 | 1210 | 0.00006 | 52 | 7 / 3 / 2 | 7 |
| 3 | 2,200 | 1211 | 0.00004 | 60 | 5 / 3 / 2 | 8 |
| 4 | 2,600 | 1212 | 0.00004 | 56 | 8 / 2 / 2 | 8 |

6. From phase 2 onward, rotate and reflect the real crops and undo the transformation for the sensor loss. Average weights every 20 updates during the last quarter of each phase, giving each new snapshot weight 0.12.
7. In phases 3 and 4, augment the sharpness of four of the eight translated views. Divide the frequency response of an alternative Gaussian by the nominal response, retain 11 symmetric taps and filter the model-made LR. Use sigmas 0.43, 0.465, 0.555 and 0.60. The remaining four views and the untranslated frame keep the fitted blur. Also pass three matching ordinary crops through the current LR trunk with gradients disabled. Match the corresponding simulated-source trunk features to these clean features with channel-normalized smooth L1 loss, removing five LR border pixels. Use weight 0.004 in phase 3 and 0.0015 in phase 4.
8. In phase 4, apply shared input/target exposure gains independently per channel. Give luminance 70% of the supervised crop loss. Increase the simulated share of supervised loss to 78% and keep a 22% ordinary anchor. Add a one-sided penalty of weight 0.016 when an ordinary crop's log luminance RMSE exceeds the original network's by the equivalent of 0.4 dB. This directs more training to source reconstruction while protecting crops where the original was already accurate.

## Checks and changes

- A first 420-update mixed fit gained 3.79 dB on model-made images but lost 0.84 dB on ordinary inputs. One easy ordinary image lost 4.30 dB. This prompted ordinary-output distillation and extra weight on low-error crops.
- After fixing the reflection convention, a 2,000-update run with ordinary distillation and real forward consistency cut the ordinary mean loss to 0.34 dB. Its simulated-source gain was 4.15 dB. Refining the two warp scales and adding full-frame registration targets reduced the mean real RGB round-trip RMSE from 4.22 to 3.42 intensity levels across these two trials. The small scale change also changed the round-trip operator. The final model's own unedited-network baseline for this metric is 12.39 levels.
- On 30 generic fit images against all 20 target images, `R.compare` gave the final simulator a mean absolute standardized discrepancy of 0.87, versus 4.49 for bicubic. Each of the six luminance spectrum bands was within about one standard error. The largest model discrepancy was the red two-pixel phase statistic at about two standard errors. Recovering canonical LR with the full-frame solver brought real red/green and green/blue detail correlations to 0.931 and 0.950. The corresponding recovered synthetic values were 0.950 and 0.933. Real images still used fewer levels and had lower highlights on average, so an exact match to the source photometry remains uncertain.

- The nominal-only second phase gained 4.37 dB on the held-out source simulation, but the gain fell to 2.17 dB when test sigma changed to 0.43 and 3.32 dB at 0.60. The third phase with sharpness augmentation gained 4.28 dB at nominal, 3.48 dB at 0.43 and 3.88 dB at 0.60. Real round-trip RMSE also fell from 2.85 to 2.71 levels. These checks favored retaining blur variation.
- A separate weighted ridge solve on the last convolution tested a common RGB correction for luminance. At 35% and 70% of the fitted update, the mean held-out source gains over the third-phase checkpoint were only 0.003 and 0.004 dB. The larger update cost 0.068 dB on one easy ordinary image. The delivered edit omits this calibration.
- One real image contained a 5 by 5 neighborhood at 255 in a channel. Assuming bounded channel values and a one-level quantization tolerance, that neighborhood limits a common blend with the channel's scene mean to roughly 0.5%. This weakens the case for correcting a substantial uniform veil across all images.

## Final verification

The saved state dict loaded strictly into `R.load()`. All 702 entries matched their original keys, shapes and dtypes, and all values were finite. The network has 16,697,987 parameters. The simulator returned the required x4-reduced RGB uint8 array and produced identical values on repeat evaluation.

Run full frames through each network in FP32, then apply `R.psnr_y` with its four-HR-pixel border exclusion and rounded, clipped output. Each row is one generic scene withheld from weight fitting. All entries are in dB.

| Scene | Modeled source, original | Modeled source, edited | Ordinary, original | Ordinary, edited | Ordinary change |
|---|---:|---:|---:|---:|---:|
| 40 | 25.805 | 29.280 | 30.080 | 29.956 | -0.124 |
| 41 | 27.472 | 30.693 | 31.603 | 31.493 | -0.110 |
| 42 | 37.019 | 42.876 | 43.979 | 43.460 | -0.520 |
| 43 | 35.786 | 43.620 | 48.070 | 47.334 | -0.735 |
| 44 | 21.918 | 25.662 | 27.029 | 26.499 | -0.530 |
| 45 | 22.462 | 26.527 | 27.929 | 27.450 | -0.480 |
| 46 | 24.417 | 28.937 | 30.043 | 29.771 | -0.272 |
| 47 | 24.957 | 28.138 | 29.027 | 28.807 | -0.221 |
| 48 | 19.235 | 22.923 | 24.194 | 24.035 | -0.159 |
| 49 | 26.508 | 30.150 | 31.109 | 30.880 | -0.229 |
| **Mean** | **26.558** | **30.880** | **32.306** | **31.968** | **-0.338** |

The modeled-source mean gain was 4.323 dB. The measured ordinary mean loss left 0.662 dB of margin against the 1.0 dB limit. As a secondary sensitivity check on the 40 fit scenes, ordinary changes ranged from -0.511 to +0.431 dB with mean -0.082 dB. In mixed-precision blur stress tests on the ten held-out scenes, the final gains were 3.588 dB at sigma 0.43 and 4.220 dB at sigma 0.60.

For every real source image, round the predicted HR image to uint8, pass it through `degrade`, and compare RGB with the observed LR after excluding a six-LR-pixel border. Mean per-image RMSE fell from 12.389 to 2.543 levels, with improvement on all 20. Mean absolute error fell from 6.345 to 1.288 levels. Red/green and blue/green fine-detail correlations in SR reduced to LR rose from 0.149 and 0.146 to 0.967 and 0.973. These are consistency checks. The real-source HR PSNR and the ordinary-input score on the unseen evaluation set remain unmeasured.

The runner booked 2,647 of 3,600 GPU seconds for diagnosis, training and verification.

## Summary

The dominant source change was lateral chromatic aberration, with about three LR pixels of displacement at the edge of a 510-pixel frame. A mild common blur accounts for most of the remaining detail loss. Training used the measured geometry, full-frame registration targets and ordinary-input supervision. The final edit gained 4.32 dB on simulated source inputs and cost 0.34 dB on ordinary held-out inputs.
