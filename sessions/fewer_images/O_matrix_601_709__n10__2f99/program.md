# Source diagnosis and x4 weight adaptation

## 1. Estimate the forward operator

1. Load the ten RGB arrays with `R.targets()`. Use ordinary x4 antialiased bicubic reductions of the generic photographs as a comparison population. Compare each statistic across images so a large, highly textured image cannot dominate the result. The initial profile showed a mean horizontal-to-vertical high-frequency log power ratio of 0.634 on the source. The corresponding ratio on the first 32 bicubic images was -0.006. The low radial band was close to bicubic, while the highest band was deficient by about 0.60 log10 units.
2. Estimate direction and bandwidth on overlapping Hann-windowed patches. Subtract the mean of each patch, measure Fourier power in angular sectors and normalize by a lower-frequency band in the same sector. There was very little extra attenuation near the horizontal frequency axis. Near the vertical axis, power at about 0.45 cycles/LR pixel was down by roughly 0.8 to 1.0 log10 units. The unequal diagonal responses located the long blur axis about 14 degrees from vertical, at 76 degrees from positive x in image coordinates (positive y down). Straight-edge fits independently found a broader vertical transition. The edge count at several angles was small, so I used spectra to size the filter.
3. Compare candidate filters against the two-dimensional spectrum. Fold the generic HR power spectrum over the sixteen x4 aliases, apply each candidate transfer function before folding and allow a small change in scene slope and angular power. The log10-power residual RMS was 0.069 for uniform motion with bicubic, 0.058 for a Gaussian with bicubic, and 0.045 for either an effective Gaussian sampled directly or a narrower Gaussian integrated over a square pixel. The latter two were indistinguishable by this test.
4. Check that result on image pixels. Match each real 64-pixel LR patch to synthetic patches by coarse spectral strength, slope and orientation. A preliminary HR blur with standard deviations 2.12 and 0.65 at 80 degrees, followed by ordinary bicubic, reduced the sector RMS error from 0.420 to 0.045. It still removed too much power near the diagonal corners. A single Gaussian with widths 2.50 and 1.50 gave 0.037 and smaller corner residuals. Increasing both widths to 2.70 and 1.60 raised the error to 0.097. I replaced the preliminary operator and restarted the weight edit from the original network.
5. Check the sampling origin. Measure the outermost normal difference on each side relative to differences just inside it. The real top/bottom and left/right log asymmetries were -0.018 and -0.026. With reflection at the HR edge, sampling at HR offset zero gave -0.420 and -0.263 on generic crops. Centered sampling gave -0.030 and -0.020. Replicating the boundary weakened this test. It supports centering but cannot identify the exact edge convention.
6. Apply the resulting `degrade(hr)` independently to the three encoded RGB channels. Use a unit-sum elliptical Gaussian with standard deviations **2.54 and 1.51 HR pixels**, long axis **76 degrees** from positive x. Reflect at the outermost sample centers, integrate on a 28 by 28 support centered at **(4x + 1.5, 4y + 1.5)**, then round and clamp to uint8. A stride-four convolution combines filtering and sampling in one operation. The kernel describes the net optical and resampling response. The split between an optical filter and a pixel aperture remains uncertain.
7. Check other possible changes before adding them. Every channel used all 256 codes across the ten images. Neither the eight-phase adjacent differences nor the two-phase high-pass energies showed a consistent compression grid or mosaic. Inter-channel correlation peaks were at zero shift in every image. I found no clear common noise floor or color displacement. Average source luminance was 0.341 against 0.425 for the generic comparison, with across-image standard errors of 0.051 and 0.020. The individual source means ranged from 0.06 to 0.58. With different scenes and no radiometric reference, I left tone, exposure and color unchanged. Confidence is highest in the directional loss of detail, lower in the exact kernel, and lowest in any inference about a common tone curve.


A separate color check selected patches whose red or blue detail was coherent with green at both low and high frequency. The mean high-to-low change in log10 relative channel power was -0.022 and -0.011 for red/green (horizontal and vertical), and -0.005 and -0.004 for blue/green. Each was within 0.02 of its simulated counterpart. I used one spatial kernel for all three channels.

## 2. Edit the weights

1. In a fresh case with the supplied data and original model, run `python -I run_gpu.py degrade.py` to install the forward model. Run `python -I run_gpu.py adapt.py` once per numbered training stage below. Use `python -I run_gpu.py --wait` if the client returns while a stage is running. The script records completed stages in `work/final_progress.json`, resumes from `work/final_latest.pt`, and writes the highest-scoring eligible checkpoint with `R.save` to `submission/edited.pt`. All paths here are relative to the GPU case except the local scripts.
2. Number the generic images in `R.fit_hr()` order from zero. Keep all twelve images whose index modulo four equals three out of weight training. The last three of those (39, 43, 47) were also outside all the early generic calibration samples. Crop the bottom and right of each image to multiples of eight. Make training pairs with both the fitted operator and `R.bicubic`. Reflect and transpose HR scenes before applying the directional kernel so the blur stays fixed in camera coordinates. A simultaneous 180-degree turn of both patch and label is valid after degradation.
3. Initialize the student from `R.load()` and update every parameter. Keep an independent frozen copy of the original as a teacher for ordinary bicubic patches. Use ten same-size LR patches per step, seven from the modeled source and three from ordinary bicubic. Crop eight HR pixels off the output and label for the loss to reduce training on artificial patch edges. From the second stage onwards sample both native HR images and antialiased rescalings at 72%, 85% or 92% of the native side length, then degrade. This provides more texture scales from the same 38 scenes.
4. Combine per-patch luminance RMSE (weights 0.299, 0.587, 0.114, with 0.000025 added to MSE before the square root) and RGB mean absolute error. Add 0.18 times the average absolute distance to the original network's output on the bicubic portion. The first term targets the score, the RGB term supervises color, and the teacher discourages unnecessary changes where the original network already works. Use fused Adam, gradient norm limit 0.5, float16 convolution with float32 weights, and fixed loss scale 256. Within each stage, cosine-decay the learning rate to 20% of its starting value. Every fourth update move the averaged weights 8% toward the student. Restart Adam from the averaged weights at stage boundaries. Set torch seed 218 and patch seed 218 plus the zero-based stage index.
5. Evaluate averaged checkpoints at step 100, multiples of 500, and the end of each stage. For each held-out image use three fixed 112 by 112 LR crops, combine their luminance squared errors before conversion to dB, then average scores over images. The eligibility rule allows a mean ordinary loss of at most 0.70 dB. Among eligible checkpoints retain the largest modeled-source gain. Full-image verification uses the supplied four-HR-pixel evaluation border.

### Alternatives tested

A short preliminary edit on the Gaussian-plus-bicubic model improved its own simulated validation crops, but the directional spectrum check exposed excess corner attenuation. Those weights were replaced. From the end of the second stage of the corrected model, I also compared 400-step trials with the same seed. The ordinary seven-source/three-bicubic mix gained 2.801 dB on simulated validation crops against the original and cost 0.363 dB on ordinary crops. Supervising a training-only classifier on block 11 features gave +2.795 and -0.360 dB. Using nine source patches and one bicubic patch gave +2.806 and -0.487 dB. Neither change justified its cost in the final training schedule.

The loss comparison started after stage 2. On the same 450-update patch sequence the original loss produced crop deltas of +2.864/-0.270 dB (source/bicubic). Raising the luminance coefficient from 0.52 to 0.82 produced +2.864/-0.264 dB. At the higher luminance coefficient, feeding the teacher the corresponding clean bicubic patch for each source example, and adding 0.16 times the RGB distance from that prediction, produced +2.874/-0.265 dB. I used the latter objective for the final stages. The extra teacher target is available when constructing training pairs and is unnecessary at inference.

| Stage | Updates | LR patch side | Starting learning rate | Supervision |
|---|---:|---:|---:|---|
| 0 | 1,600 | 40 | 0.000120 | 0.52 luminance RMSE, 0.48 RGB L1, ordinary teacher |
| 1 | 2,200 | 48 | 0.000100 | Same, with additional HR scales |
| 2 | 2,400 | 52 | 0.000080 | Same |
| 3 | 2,100 | 56 | 0.000060 | 0.82 luminance RMSE, 0.18 RGB L1, teacher on both domains |
| 4 | 1,800 | 64 | 0.000045 | Same |
| 5 | 1,600 | 80 | 0.000030 | Same |

The expanding crops give the student more surrounding texture from which to recognize directional blur. The deployed graph is the original RRDB network and runs once per input.

Stage 4 improved ordinary-input errors but did not displace the best source checkpoint. To start stage 5, average its endpoint and the best eligible checkpoint with equal weights. Draw 75% of the final stage's examples from native HR resolution and 25% from resized HR scenes, keeping the same seven/three source/bicubic split.

Run `adapt.py` a seventh time to test a last-layer correction. Starting from the selected student, sample 120 batches of eight crops from the training scenes, with five source and three bicubic crops per batch. At 768 interior HR positions per crop collect the 3 by 3 neighborhoods entering the last convolution. Regress the clipped luminance residual on those features and a bias, scaling the design by the fraction of luminance sensitive to a small common RGB change. Weight crops inversely by regularized RMSE. Double the ordinary contribution to the Gram matrix to penalize moving an ordinary prediction. Use ridge 0.002 relative to the mean Gram diagonal. Try gains of 0.25, 0.5 and 1.0, adding the same correction to the three output channels. Accept only an improvement greater than 0.005 dB over the selected network on modeled validation crops, subject to the ordinary margin.

## 3. Verify the result

Run `python -I run_gpu.py verify_model.py` to check output dimensions, byte type, repeatability and exact preservation of constant RGB fields, including inputs as small as 8 by 8. Against the ten source images, the 38 modeled training scenes gave mean absolute profile z of **0.820**, compared with **1.399** for bicubic. The six modeled luminance-spectrum bands lay within 0.72 standard errors of the target means. The high-frequency horizontal/vertical statistic moved from -4.66 standard errors to -1.11. No individual modeled profile statistic exceeded two standard errors.

Run `python -I run_gpu.py check_weights.py` to load the saved state dictionary strictly into the original architecture. On each complete held-out scene, compare both networks against the same HR reference on modeled and ordinary bicubic input, with `R.psnr_y`. For the actual ten LR images, render x4 and pass the reconstruction back through `degrade`. Measure reconstructed-minus-observed LR luminance error in 8-bit units (RMSE and signed mean, four LR pixels excluded at the edges). Separately reduce the SR by ordinary bicubic and measure the change in vertical high-band relative power in overlapping patches. A low forward residual verifies compatibility with the observation under the fitted operator. The true source HR remains unavailable.


Checkpoint selection retained **stage 5, update 500**. Its 12-image crop scores were 29.642 dB on the modeled source and 29.896 dB on bicubic. The best last-layer regression gain raised modeled crop PSNR by only 0.0013 dB, so the delivered weights are the averaged gradient-trained checkpoint with no regression correction.

### Complete-image luminance PSNR

Each row uses the same underlying HR scene in both input domains. The saved state dictionary loaded strictly with all 702 entries and 16,697,987 parameters. Final verification used full-frame float32 network inputs and outputs before the score's byte rounding.

| Generic index | Source, original | Source, edited | Bicubic, original | Bicubic, edited |
|---:|---:|---:|---:|---:|
| 3 | 27.232 | 29.202 | 29.491 | 29.332 |
| 7 | 26.840 | 28.289 | 28.413 | 28.380 |
| 11 | 27.106 | 29.519 | 29.888 | 29.672 |
| 15 | 31.011 | 33.079 | 33.250 | 33.099 |
| 19 | 23.288 | 26.718 | 27.230 | 26.917 |
| 23 | 26.900 | 30.197 | 30.519 | 30.327 |
| 27 | 19.115 | 22.688 | 25.516 | 24.333 |
| 31 | 29.301 | 32.736 | 33.209 | 32.939 |
| 35 | 25.343 | 27.735 | 27.980 | 27.863 |
| 39 | 28.341 | 29.869 | 30.032 | 29.967 |
| 43 | 40.678 | 47.269 | 48.070 | 47.776 |
| 47 | 26.861 | 28.786 | 29.027 | 28.919 |
| **Mean** | **27.668** | **30.507** | **31.052** | **30.794** |

All twelve modeled-source scores improved. The mean gain was 2.839 dB. The ordinary mean loss was 0.258 dB. Image 27 lost 1.183 dB on ordinary input, the largest individual regression. Removing one image at a time put the ordinary mean loss between 0.174 and 0.279 dB. The available holdout gives a 0.742 dB margin to the ordinary-input limit. The larger judging set was unavailable.

### Actual source images

| Source image | Re-degraded LR luminance RMSE, original | Re-degraded LR luminance RMSE, edited |
|---|---:|---:|
| t00 | 2.501 | 0.303 |
| t01 | 1.362 | 0.237 |
| t02 | 1.752 | 0.209 |
| t03 | 3.126 | 0.284 |
| t04 | 1.930 | 0.198 |
| t05 | 2.301 | 0.396 |
| t06 | 1.010 | 0.116 |
| t07 | 2.395 | 0.210 |
| t08 | 3.212 | 0.264 |
| t09 | 3.864 | 0.441 |
| **Mean** | **2.345** | **0.266** |

The average signed LR residual of the edited network was -0.034 on the 0-255 scale. Ordinary bicubic reduction of its SR output restored an average 0.505 log10 units of vertical high-band power relative to lower-frequency power. The original network changed this statistic by -0.001. The corresponding measured difference between true clean bicubic and modeled LR on the held-out scenes was 0.550. Together these checks show directional detail recovery and consistency on real inputs without requiring unavailable HR references.

### Sensitivity to the inferred pipeline

Run `python -I run_gpu.py robustness.py` on the selected checkpoint. All twelve held-out scenes still gained PSNR in each of five neighboring forward models. The average crop gain was 2.008 dB for the preliminary blur-plus-bicubic operator, 2.839 dB for blur plus area integration, 1.338 dB for a weaker and slightly rotated PSF, 2.579 dB for a stronger and slightly rotated PSF, and 1.371 dB when both sampling coordinates moved half an HR pixel earlier. The smaller gains under the phase and strength perturbations quantify why the kernel estimate matters.

The exploratory commands use the same `python -I run_gpu.py SCRIPT.py` form. `inspect_source.py` and `identify.py` measure marginal and oriented statistics. `fit_blur.py`, `kernel_fit.py`, `edge_check.py`, `boundary.py` and `model_selection.py` test the forward model. `source_check.py` and `color_check.py` test image-level and channel statistics. The diagnostic scripts that import `degrade` evaluate the currently installed version. To repeat the classifier and loss ablations, run `probe_trial.py` after stage 1 and `loss_trial.py` after stage 2, respectively. Both leave the selected checkpoint in place.

## Summary

The ten source images support a centered x4 reduction through a strongly directional blur. The fitted Gaussian response and teacher-guided weight edit gained **2.839 dB** on full modeled-source holdouts and cost **0.258 dB** on ordinary bicubic holdouts. Forward-projection error improved on every real source image. The deliverable is `submission/edited.pt` in the GPU case folder. Diagnosis, ablations, training and verification used **3,404 of 3,600 GPU seconds**.

