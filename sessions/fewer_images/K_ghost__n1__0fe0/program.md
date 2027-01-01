# Source diagnosis and weight adaptation

1. Reserve the last ten of the 50 generic HR images (indices 40 through 49 in loader order). Use only the first 40 for training. Inspect the one 336 by 510 target in RGB and measure its statistics. Much of the sky has a nearly constant red channel. In 74,531 pixels whose entire 11 by 11 red neighborhood was below 5, the red values 0, 1, 2 and 3 occurred 1,278, 62,268, 10,960 and 25 times. This provides a dark-field measurement without needing a photograph of a calibration target.
2. Check spatial structure before assigning a cause. After subtracting an 11 by 11 local mean, the red-floor lag correlations were 0.075 horizontally, 0.055 vertically, 0.161 along the down-right diagonal and 0.013 along the other diagonal. The effect persisted in just the top 60 rows. The directional power deficit in textured patches also followed the down-right diagonal. Broad radial spectrum and global contrast alone obscured this distinction. Several global statistics, especially median detail and chroma spread, reflect how much blue sky the scene contains.
3. Test a centered elliptical Gaussian with HR standard deviations 2.85 and 1.05 pixels at 40 degrees, and weak clipped noise before subsampling. A short 240-step edit on this model improved its own mean simulated Y-PSNR by 1.55 dB, but cost 0.83 dB on clean crops. Interpolating 40% of the update gave +0.61 and -0.17 dB respectively, providing an early usable checkpoint. The spectral check rejected the Gaussian as the final model. At radial frequencies 0.375-0.450 and 0.450-0.525 cycles/LR pixel, the median log power ratios between diagonals were -0.55 and -0.27 on the target, versus -0.82 and -0.61 on the Gaussian simulations. The target's directional contrast recovered sooner.
4. Fit the silhouettes of the straight struts against the sky. Use each row's RGB samples, allow linear intensity slopes on each side, and fit common edge position, tilt and transition width across the scan lines with a robust loss. Add a second, displaced copy of the transition. Across four near-vertical edges, the secondary fractions were 0.290, 0.297, 0.287 and 0.343, at projected displacements of -1.13, -1.21, -1.26 and -1.28 LR pixels. Two differently tilted edges gave -1.60 and -1.47 pixels along their scan axes, consistent with displacement of about 5 HR pixels left and 3 up. A trial inverse with a one-LR-pixel diagonal displacement and a 25% echo gave a 0.5th percentile of -22.6 red code values near dark edges for the wrong direction and -2.5 for the fitted direction. Edge position residuals followed the slant and varied smoothly, offering little support for independent pixel-position jitter.
5. Use an area-sampled two-exposure model for the first two training stages. Smooth each HR RGB channel using the separable three-tap kernel (0.08, 0.84, 0.08). Add independent Gaussian noise with standard deviation 2.8 on the 0-255 scale and clip. Blend 70% of this image with 30% of a displaced copy, using the same noisy exposure for both terms. The weaker copy reads 5 HR pixels to the right and 3 down, placing its visible echo left and up. Average each aligned 4 by 4 cell, round and return uint8 RGB. Reflect samples at image boundaries and fix the noise seed. The echo's existence, sign and approximate weight are the strongest inferences. The exact footprint, sampling origin, optical smoothing, noise law, and noise placement are less certain. In the image interior the linear averaging and blending commute.
6. Compare alternative footprints on generic scenes in both orientations. A two-copy area model predicted a dark-field residual variance of 0.116 code values squared, versus 0.114 measured with the same red-floor selection. The symmetric Gaussian predicted 0.079. An antialiased cubic two-copy model fit the spectral rebound well, but gave dark-field variance 0.069. Bright edges did not increase the fraction of nearby zero-valued red pixels as a negative-lobed filter might. These results favor a narrow, positive sampling footprint. The 2- and 8-pixel phases gave no consistent evidence for a Bayer pattern or LR JPEG block boundaries. Almost all channel levels were occupied. No independent evidence identified a global tone curve or color transform, so the model preserves both.



7. Check the remaining sampling assumptions. On normalized 32 by 32 spectra, compare six two-exposure footprints on 30 generic scenes, with ten other training-pool scenes for calibration. Regularized within-class spectral distance favored a narrow Gaussian (0.98), area averaging (1.02) and the initial smoothed area model (1.04) over a wider preblur (1.26) or antialiased cubic (1.37). Area and narrow Gaussian were often confused on the calibration scenes. A separate stress test showed that recomputing a shifted LR grid one HR pixel away in both axes could reduce the warm-up edit's gain from 4.69 dB to 0.44 dB on ten additional crops. Absolute registration therefore matters, although the image interior cannot identify it.
8. Examine the actual frame boundaries. In the clipped sky, red second-difference energy tangential to the first row was 1.68 times that of interior rows, versus 0.87 on the left edge. A block bootstrap also found elevated top-edge luminance energy. A green-minus-blue contrast did not reproduce the increase, so scene content, sensor correlations or boundary handling could contribute. Reflected-noise simulations with an earlier vertical sample increased top-row variance. As a conservative adjustment, use a vertical center half an HR pixel earlier than the geometric center, and retain the horizontal center. This is an estimate with low confidence.
9. Use the final `degrade.py` for the later training stages. Add weak Gaussian noise (standard deviation 2.8 codes, per channel), clip to [0, 255], then apply the two sampling footprints and round once. Both footprints are positive isotropic Gaussians with HR standard deviation 1.13 pixels, close to the per-axis RMS width of a four-pixel cell. In each 4 by 4 cell, with origin at its first pixel, the main footprint is centered at (column 1.5, row 1.0), and the 30% exposure at (6.5, 4.0). Thus the same noise realization contributes to both copies. The combined kernel has unit gain and is evaluated with stride four and reflected boundaries. This compact model captures the observed echo without assigning the scene's unusual blue color to the sensor. The weak noise level, its independence across channels, the precise interpolation weights and the absolute registration remain uncertain.

## Weight edit

Start from `R.load()`. From each of the 40 training photographs, create four orientations before degradation. On alternate stages, mirror the HR image before creating those orientations. Build both source and ordinary `R.bicubic` pairs. Do not flip or rotate an already degraded source pair because that changes the direction of its echo. A 180-degree augmentation is allowed for the clean pairs.

Train all 16,697,987 parameters with Adam. Every minibatch contains eight patches from randomly chosen images. Discard a ten-HR-pixel margin before computing the loss. Use 0.58 times mean per-patch luminance RMS error (with a 0.005 floor inside the smoothed norm) plus 0.42 times RGB mean absolute error. The first term targets the judged channel while the second retains color supervision. Clip gradient norm at 0.5, use mixed precision for convolutions, and update float32 weights. Within each stage the learning rate follows a cosine from its initial value to 18%. Evaluate an exponential moving average of parameters with update fraction 0.015 after its startup period.

| Stage | Source model | Adam steps | Initial learning rate | LR patch side | Clean patches per batch |
|---|---|---:|---:|---:|---:|
| 1 | Area warm-up | 1,900 | 0.00014 | 40 | 3 |
| 2 | Area warm-up | 2,200 | 0.00009 | 48 | 2 |
| 3 | Final footprint | 2,200 | 0.00007 | 56 | 2 |
| 4 | Final footprint | 2,000 | 0.000045 | 64 | 2 |
| 5 | Final footprint with area-model replay | 1,800 | 0.00004 | 64 | 2 |

Starting in stage 2, add 0.12 times RGB absolute deviation and 0.08 times smoothed luminance RMS deviation from the frozen original network on the clean patches. The first warm-up stage lost 0.63 dB on clean selection crops. Clean-output distillation and larger crops reduced that loss to 0.47 dB in stage 2 while raising the simulated-source gain from 3.46 to 3.59 dB. Larger patches also give the network more context to distinguish a displaced exposure from an ordinary repeated edge. In stages 4 and 5, rescale one of the four HR views per scene by 0.72, 0.84, 0.94 or 1.08 before making both pairs. This varies native edge sharpness while keeping LR and HR in register.

Select checkpoints on two fixed 128 by 128 LR crops from each of the ten reserved images, averaging Y-PSNR first within image and then across images. Require mean clean loss below 0.72 dB and improved modeled-source gain. Reevaluate the warm-up checkpoint on the revised forward model before comparing stage 3. On the revised model, the area warm-up checkpoint gained 2.44 dB. Stage 3 raised that gain to 3.75 dB and stage 4 to 3.82 dB. Clean losses were 0.45 and 0.40 dB. On another crop per image the stage-4 gains were 5.22 dB for the final model and 3.62 dB for the area model. This gap motivated stage 5. Replay area-sampled source pairs for one of the four pre-rotated views per training image, retaining the final model for the other three. Accept the trial only if clean loss stays below 0.60 dB, nominal gain drops by less than 0.18 dB, and the weighted improvement (65% nominal, 35% area) exceeds 0.025 dB. Only the selected state dictionary is needed at inference.



The replay trial was selected. Compared with stage 4 it gave up 0.047 dB on nominal selection crops, gained 0.298 dB on the alternative footprint, and reduced the bicubic loss to 0.378 dB. The final selection-crop gain on the nominal footprint was 3.771 dB. All final-stage HR supervision came from the first 40 generic images. The target supplied diagnostic measurements and consistency checks only.

## Reproduction

From a fresh case with the supplied loader and original weights, run `python -I run_gpu.py degrade.py` once to stage the simulator. Then run `python -I run_gpu.py adapt.py` five times. Each call completes one row of the table and records its selection in `work/echo_stages.json`. Stages resume from `submission/edited.pt`, and each initializes a fresh optimizer. NumPy patch sampling uses seed 1749 plus the zero-based stage index. Torch uses 813 plus that index. The early Gaussian experiment is dispensable for reproduction because the two-exposure training restarted from the original weights.

Run `python -I run_gpu.py validate_final.py` for state-dictionary, minimum-size, repeatability, whole-image and target checks. Run `python -I run_gpu.py footprint_check.py` for the dark-field and spectral measurements, and `python -I run_gpu.py stress.py` for the additional crop and nuisance-parameter checks. The diagnostic scripts in `diagnostics/` record the earlier investigations.

## Final checks

Whole-image luminance PSNR uses the original ten reserved scenes, a four-HR-pixel border exclusion, and tiled inference with 32 LR pixels of surrounding context. Accumulate squared errors across tiles before computing each image's PSNR. The whole-image mean on source simulations rose from 26.906 to 31.403 dB. The ordinary bicubic mean moved from 32.306 to 32.027 dB.

| Reserved image index | Bicubic change, dB | Modeled-source change, dB |
|---:|---:|---:|
| 40 | -0.081 | +2.938 |
| 41 | -0.078 | +2.801 |
| 42 | -0.649 | +6.198 |
| 43 | -0.313 | +10.334 |
| 44 | -0.629 | +4.251 |
| 45 | -0.445 | +4.029 |
| 46 | -0.249 | +4.468 |
| 47 | -0.131 | +3.552 |
| 48 | -0.028 | +3.257 |
| 49 | -0.188 | +3.149 |
| **Mean** | **-0.279** | **+4.498** |

On the actual target, reapplying the final imaging model to the reconstruction raised LR consistency Y-PSNR from 35.32 to 50.56 dB and reduced RGB mean absolute error from 2.52 to 0.81 codes. A separate edge test bicubically downsamples the reconstruction and refits the weak echo on the four strut edges. The original network yielded echo fractions 0.272, 0.292, 0.279 and 0.338. The adapted network yielded 0.160, 0.207, 0.038 and 0.163. All four weakened. The real target has no HR reference, so the full-reference gain is measurable only on simulations.

Strict reload into an original network succeeded. All 702 state tensors had the expected shapes and finite values, totaling 16,697,987 values. The simulator returned repeatable uint8 RGB at the correct quarter resolution, including on an 8 by 16 input.

The final simulator reproduced the target's dark-floor residual variance (0.111 versus 0.114 squared codes) and the stronger down-right covariance (0.011 versus 0.017). It underestimated residual covariances at adjacent pixels, especially horizontally. In seven increasing radial frequency bands, real-target log power contrasts between the two diagonals were -0.210, -0.369, -0.624, -0.548, -0.269, -0.086 and -0.007. Across 24 generic scenes in two orientations the model medians were -0.195, -0.406, -0.567, -0.462, -0.233, -0.074 and -0.014, versus values near zero for bicubic. The trough and recovery agree, with a somewhat deeper trough in the real image.

On the additional stress crops, final gains were 5.19 dB on the nominal model, 4.00 dB on area warm-up pairs, 3.34 and 3.92 dB with weaker and stronger echoes, and 2.47 dB with a four-by-four HR displacement. For area models shifted one HR pixel in both axes, gains fell to 1.35 and 1.75 dB. The antialiased cubic alternative gave only 0.77 dB. These deliberately varied models illustrate the sensitivity to unobserved sampling details. On ordinary bicubic versions of the same crops, mean changes under the four quarter-turn orientations were -0.20, -0.23, -0.28 and -0.20 dB.

## Summary

A roughly 30% exposure displaced five HR pixels left and three up explains the directional echo. Training the original network to undo it reduced the echo on the real image. On ten reserved whole images the edited weights gained 4.50 dB under the estimated source pipeline and lost 0.28 dB on ordinary bicubic input. The sampling origin and core blur remain the main uncertainties. Total booked GPU time was 1,972 seconds.
