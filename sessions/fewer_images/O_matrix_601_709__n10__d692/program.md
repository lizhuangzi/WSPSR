# Adapting the x4 RRDB network

From this case folder, run `python -I run_gpu.py degrade.py` to install the forward model in the case's GPU work folder. Then run `python -I run_gpu.py adapt.py`. The default entry point compares candidate operators, trains from the original network, selects the weights, writes `submission/edited.pt` on the GPU and evaluates the file after reloading it. Use `python -I run_gpu.py --wait` if the foreground call returns while the job continues.

## 1. Identify the forward operator

1. Reserve the last 12 of the 50 generic HR images. Use the first 38 for training and subsets of those for fitting the degradation. Keep the ten source images in their observed orientation. Their HR counterparts are unavailable.
2. Compare the ten LR images with ordinary x4 antialiased bicubic reductions on the first 30 generic scenes using `R.profile`. Source log horizontal-to-vertical high-frequency luminance power averaged 0.634, versus -0.001 on bicubic. Nine of ten ratios were positive by at least 0.32 dex. The highest radial band was 0.615 dex weaker than bicubic, relative to low-frequency luminance.
3. Window overlapping 64 by 64 LR patches with a Hann window at stride 32. Normalize each power spectrum by its mean power from 0.055 to 0.14 cycles/LR pixel. Pool within each image, then compare log spectra at 15-degree intervals relative to the 0.09-cycle band. At 0.44 cycles/pixel the target response relative to that band was -1.83 dex along x, -2.57 at 75 degrees and -2.60 along y. The corresponding generic bicubic values were -1.77, -1.85 and -1.87. The diagonal asymmetry helps determine the sign of the tilt.
4. Compare candidate HR Gaussian prefilters followed by bicubic, four-by-four area, or centered bilinear sampling. Use 30 generic luminance crops, transposing alternating crops, and compare the occupied angular sectors from 0.37 through 0.62 cycles/pixel. A 2.1 by 0.65 HR-pixel standard deviation ellipse at 75 degrees followed by area averaging gave 0.052 dex RMS mismatch. The best tested bicubic and bilinear candidates gave 0.100 and 0.126 dex. The bicubic candidates suppressed too much corner-frequency power. Use 0.75 pixel on the minor axis, since the area candidate slightly overpredicted power near Nyquist.
5. Apply the same unit-sum Gaussian to each RGB channel in code-value space. Measure the major-axis angle clockwise from the positive column direction with rows increasing downwards. Truncate the Gaussian at +/-8 HR pixels on each coordinate. Average each aligned four-by-four cell, round once to uint8 and use symmetric extension at image boundaries. The code fuses the two linear operations into a 20 by 20 strided convolution. The LR pixel centers correspond to HR coordinates (1.5 + 4j, 1.5 + 4i).
6. Check what the measurements identify. The orientation-dependent loss of detail is convincing. The effective bandwidth is better determined than the exact physical filter or its factorization. Outer-strip log gradient energies were -0.30 and -0.36 at the top and bottom. A simulated reflected-boundary sampler shifted by two HR pixels produced about -1.07 at one edge and -0.20 at the other. Centered sampling fits better under that boundary assumption. Two-phase spectral correlations were weak, so absolute registration and the boundary rule remain uncertain.
7. Test possible additional operations. RGB cross-spectrum phases showed no consistent channel displacement. Adjacent-pixel differences grouped by position modulo eight showed no recurring block boundary. Dark and bright scenes had very different ranges, pooled histograms used intermediate levels, and the data contained both black and white. Chroma-detail slopes depended on scene and channel. There was insufficient evidence for an exposure, gamma or white-balance correction. High-order residuals in flat patches were small and scene-dependent. Leave noise, JPEG, chroma subsampling and tone changes out of the model.
8. Compare the finished operator with the target profile. Over 22 statistics the mean absolute standardized discrepancy fell from 1.38 for bicubic to 0.75 for the model. The directional statistic was 0.498 versus the observed 0.634. The model still produced somewhat sharper isolated edges than the target collection. For example, median normalized central slopes of selected vertical edges were 0.575 for the nearby area candidate and 0.417 on target. Edge content differed across collections, and broadening the kernel to fit that statistic would sacrifice the spectral fit.



## 2. Edit the weights

1. Load the original unmodified architecture with `R.load()`. For each of the first 38 generic HR images make four aligned views, using HR row/column offsets (0,0), (1,2), (2,3), (3,1). Crop the remaining extent to multiples of eight. Transpose views 1 and 3, and reverse the first axis of views 2 and 3, before generating LR. Generate both source and ordinary bicubic LR for every view. Sample matching HR and LR crops. A joint 180-degree rotation preserves the orientation of the elliptical kernel.
2. Update all SR parameters with Adam. Start with 450 steps, batch 10, 40 by 40 LR crops, seven source and three ordinary crops per batch, initial learning rate 0.00008 and seed 176. Use 52% per-patch luminance RMS and 48% RGB absolute error. Exclude an eight-HR-pixel margin from each crop loss. Save a usable checkpoint at step 40. The 450-step edit gained 1.735 dB on source-model validation crops and lost 0.773 dB on ordinary crops, including a 3.349 dB ordinary loss on one image.
3. Increase the ordinary share to four in ten. Reset Adam and run 2,800 steps from that checkpoint, initial rate 0.00011 and seed 904. Weight each crop by the square root of 0.03 divided by its bilinear-upsample luminance RMS error plus 0.006, clipped to [0.45,2]. This gives easy patches greater influence. Across both stages, use bfloat16 forward passes, float32 losses, a cosine schedule ending at 12% of the initial rate, and gradient-norm clipping at 1. The validation-crop means became +1.942 dB on source and -0.354 dB on ordinary.
4. Add two HR views per scene, resized to 72% and 88% of native dimensions with antialiased bicubic interpolation with dimensions rounded down to multiples of eight. Create source and bicubic LR from those new HR labels. Train another 3,000 steps in float16 on 48 by 48 LR crops (seed 679, batch ten, four ordinary). Use a cosine learning rate from 0.00008 to 15% of that value. The crop loss combines luminance RMS, RGB absolute error and absolute luminance error averaged in 8 by 8 HR cells with weights 0.55, 0.37 and 0.08. Exclude 12 HR pixels at the boundary. Use the same difficulty weighting as the preceding stage.
5. During this stage, also ask a temporary 1 by 1 readout of the 64 trunk channels to predict the known input domain. Normalize each feature vector by its RMS across channels. Use binary cross-entropy on interior positions with multiplier 0.0018 and downweight nearly flat patches. Train the readout from zero with Adam starting at 0.003. Average the SR weights every five updates with a 5% contribution from the current iterate. Remove the readout and its hook before saving. This trains the shared network to distinguish the two blur patterns. Inference uses the original RRDB architecture alone.
6. Refine on 64 by 64 LR crops for another 1,800 steps with seed 1339. Alternate one and two ordinary crops in batches of eight. Use Adam at 0.00006 with cosine decay to 12%, float16 forward passes, and the same moving average. Use full-image bilinear-upsample luminance RMS as a difficulty estimate separately for each HR view and domain. Give 60% of the objective to luminance MSE weighted inversely by squared image difficulty. The balance combines luminance RMS and RGB absolute error. This gives a closer approximation to averaging luminance PSNR across images and lets the network use more surrounding texture to recognize the input domain.
7. Compare the averaged weights before and after the last refinement, plus their halfway interpolation. Start with the earlier weights and accept a candidate with at least 0.01 dB more mean source-model PSNR on the eight selection images, a mean ordinary loss of at most 0.70 dB and a worst individual ordinary loss of at most 1.6 dB. Save the selected state dictionary with `R.save`. This leaves a margin against the requested 1 dB mean limit.

## 3. Verify the result

1. For quick checks, use two 96 by 96 LR crops on each generic image numbered 38 through 45 (zero-based), positioned at fractions (0.28,0.30) and (0.64,0.74) of the allowable crop-origin range. Pool the two MSEs within each image, excluding a 20-HR-pixel crop border. Average image PSNRs. Full-image checkpoint selection and the final audit use `R.psnr_y` with its usual four-pixel border.
2. On full generic HR images, generate both LR domains, run the original and selected networks, and compare against the same HR label. Images 38 through 45 guide selection. Images 46 through 49 are used only in the final audit. Compare full-image means and individual losses.
3. On real LR, reapply the fitted operator to the rounded SR reconstruction. Measure four-pixel-interior luminance RMSE in 8-bit code values and mean absolute horizontal and vertical HR luminance differences. A successful round trip checks fidelity to the observed image conditional on the operator. HR accuracy on the real source cannot be measured here.
4. Check the temporary domain readout on held-out pairs and on the real images before it is removed. On the 3,000-step trial, the mean source probabilities were 0.988 on held-out source-model crops and 0.037 on ordinary crops. Every real image scored at least 0.885. These are readout scores trained on synthetic domain labels, so they support the spatial diagnosis without establishing that the physical pipeline is unique.
5. Load the saved dictionary strictly into a fresh original network and check every tensor for finite values. Check the forward model on a constant RGB image with an eight-pixel side as well as on the full evaluation images.

## Trials that guided the choices

- Bicubic alone missed the directional detail loss. Some tested bicubic-plus-Gaussian variants matched the lower radial bands but attenuated the high diagonal bands too strongly. Centered bilinear variants also had larger angular mismatch than the selected area model.
- The short mixed-domain edit oversharpened some ordinary input. Increasing ordinary sampling and weighting easy regions improved retention. Domain supervision, scaled training views, tighter numerical precision and averaged weights were introduced together. The experiments measure their combined effect.
- As a diagnostic, add an upsampled LR residual to the stage-two reconstruction using the known operator for each validation pair. One oracle correction improved average crop PSNR by only about 0.05 dB on source and 0.08 dB on ordinary. Further iterations changed little. The submitted network performs its normal single forward pass.


## Final measurements

The completed program selected the halfway weight interpolation. On the eight selection scenes, the earlier checkpoint, halfway mixture and fully specialized checkpoint gained 2.408, 2.456 and 2.458 dB respectively on the source model. Their ordinary losses were 0.337, 0.361 and 0.416 dB. The additional 0.002 dB from full specialization fell below the selection threshold.

Full-image luminance PSNR in dB follows. The last four rows were reserved until after checkpoint selection.

| Generic image | Source model, original | Source model, edited | Bicubic, original | Bicubic, edited |
|---|---:|---:|---:|---:|
| 38 | 29.435 | 30.394 | 30.498 | 30.457 |
| 39 | 28.655 | 29.862 | 30.032 | 29.991 |
| 40 | 28.427 | 29.961 | 30.080 | 29.934 |
| 41 | 30.086 | 31.376 | 31.603 | 31.514 |
| 42 | 39.733 | 43.400 | 43.979 | 43.517 |
| 43 | 41.526 | 47.281 | 48.070 | 47.124 |
| 44 | 23.686 | 26.154 | 27.029 | 26.373 |
| 45 | 24.641 | 27.407 | 27.929 | 27.424 |
| 46 | 27.404 | 29.683 | 30.043 | 29.778 |
| 47 | 27.179 | 28.768 | 29.027 | 28.855 |
| 48 | 21.897 | 23.936 | 24.194 | 24.112 |
| 49 | 28.562 | 30.728 | 31.109 | 30.896 |
| **Mean** | **29.269** | **31.579** | **31.966** | **31.665** |

From unrounded measurements, the mean changes over all 12 were +2.310 dB on simulated source and -0.302 dB on bicubic. The four fresh scenes averaged +2.018 and -0.183 dB respectively. The largest individual bicubic loss was 0.946 dB. The measured mean leaves 0.698 dB of margin against the ordinary-input limit. The evaluation set used for external scoring is unavailable.

All ten real LR inputs improved in round-trip luminance RMSE. In input order, the original errors were 2.149, 1.170, 1.470, 2.669, 1.625, 1.951, 0.867, 2.072, 2.788 and 3.308. The edited errors were 0.233, 0.194, 0.216, 0.175, 0.118, 0.257, 0.077, 0.124, 0.129 and 0.191. The mean fell from 2.007 to 0.171 code values. Mean absolute vertical HR luminance differences rose from 1.830 to 2.614 and horizontal differences from 2.257 to 2.678, consistent with stronger compensation in the more attenuated direction.

The end-to-end replay from original weights took 1,198.4 GPU seconds and verified 702 finite state-dictionary tensors containing 16,697,987 elements.

## Summary

The ten images support a nearly vertical, tilted blur before x4 reduction. A centered area model with a 2.1 by 0.75 HR-pixel Gaussian at 75 degrees captured the main directional signature. Mixed-domain training and checkpoint interpolation gained 2.31 dB on held-out simulated source images while costing 0.30 dB on ordinary bicubic input. The submitted 67,004,468-byte state dictionary reloaded in the original network. Total booked use was 2,625 of 3,600 GPU seconds, including diagnosis, trials, end-to-end replay and verification.
