# Source adaptation for x4 super-resolution

## Estimate the imaging pipeline

1. Reserve generic images 38 through 49 (zero-based, in the order returned by `R.fit_hr()`) for reconstruction checks. Use only earlier generic images to calibrate the degradation. The ten source images have no paired HR references.
2. Compare source LR images against ordinary bicubic reductions. In the six radial luminance power bands, the source and bicubic means agree in the lowest band. In the highest two, the source means are -3.474 and -4.247 relative to low-frequency power, against -2.629 and -3.123 for bicubic. The loss of fine detail also appears in edge profiles. Among isolated, near-axis steps, the median across images of the 95th-percentile normalized one-pixel step height is 0.593 on the source and 0.825 on bicubic.
3. Check for competing explanations. Mean absolute horizontal and vertical differences by phase modulo eight show no recurring JPEG boundary. Fine-detail energy has little variation by phase modulo two. Cross-channel Fourier phases show no consistent red/green or blue/green offset. Flat-region mixed differences are close to quantization scale. All 256 levels occur in each source channel across the collection. Individual source scenes have different brightness ranges. These observations support leaving colour, tone and noise alone. A smooth pre-quantization tone curve is difficult to identify from unrelated scenes.
4. Fit the spatial response on high-detail 48-pixel patches. Measure horizontal/vertical and diagonal log-power profiles, normalize within each sector at 0.19 cycles/LR pixel, then compare scene means using the between-scene covariance with diagonal shrinkage. An early model applied a 1.85-HR-pixel Gaussian before antialiased cubic resizing. Its overall radial spectrum matched, but its directional frequency curve had a covariance-weighted squared distance of 5.51. Gaussian blur of 2.32-2.42 HR pixels followed by cubic point sampling scored 0.88-0.80. Blurred area sampling was close (0.88 at 2.0 HR pixels). An LR Gaussian after bicubic scored 1.88 at its best tested setting. Slanted-edge alias measurements also permitted some energy past the LR Nyquist frequency.
5. Use one effective, separable Gaussian with standard deviation **2.36 HR pixels**, sampled every four pixels, centered at `4*i + 1.5` on each axis. Use 22 taps, normalized to unit sum, and symmetric extension at the image edges. Filter RGB channels independently in their supplied code values and round once to uint8. The slight difference from the 2.42-pixel trial accounts for the half-pixel cubic sampler in that trial. This effective point-spread function captures the measured band shape. The exact optical blur, resizer and border implementation cannot be uniquely separated with these images.

## Train the weight edit

1. Start the original 23-block network as the student and keep a frozen copy as the clean-input teacher. Train all existing weights. For each of the first 38 generic scenes, prepare its original resolution and a second view with a random 0-3-pixel HR offset. Two thirds of second views are also reduced in size by area sampling, by a factor uniform on [0.63, 0.94]. Crop to multiples of eight. Compute both the source-model LR and ordinary bicubic LR from each resulting HR. Regenerate the second views for each stage.
2. Sample ten aligned HR/LR crops per update. Apply the same random transpose and reflections to each batch. With probability 0.45, apply a per-example affine intensity augmentation with gain in [0.78, 1] and offset in [0, 1 - gain]. Applying it to both sides preserves the reconstruction target. Exclude a 16-HR-pixel margin from reconstruction losses to reduce the influence of artificial patch boundaries.
3. Minimize a weighted luminance squared error and RGB absolute error. For the initial stages the luminance term is per-crop MSE divided by the detached square root of MSE plus 0.000035 inside the root. Add an absolute loss between the bicubic reduction of the prediction and the known bicubic LR. This teaches the student the recoverable low-frequency detail explicitly. On clean inputs also penalize RGB disagreement with the original network, with extra weight where the teacher already reconstructs accurately. The coefficients are 0.53 luminance, 0.32 RGB, 0.14 bicubic consistency and 0.18 clean teacher. All losses use image values in [0, 1].
4. Use Adam, gradient norm clipping at 1.0, FP16 convolution with FP32 weights, and a cosine learning-rate schedule within each stage. Save early and intermediate usable weights. At each completed stage, use an exponential average of weights tracked every eight updates with blend factor 0.075 after its warm-up.

## Evidence behind the training choices

- A 240-update pilot on the initial Gaussian-plus-cubic model improved model-made crop Y-PSNR by 2.675 dB. Its mean bicubic loss was 0.709 dB and one clean scene lost 2.204 dB. This prompted the clean-output teacher constraint and a larger early proportion of clean pairs.
- After the directional checks, restart from the original network with the 2.36-pixel effective filter. At 1,000 updates, the revised model gained 3.234 dB on four held-out windows per image, with clean mean loss 0.249 dB and largest loss 0.627 dB. These synthetic gains are measured against different forward models in the pilot and restart.
- After 3,200 updates the full-image check gave a 3.458 dB model-made gain and a 0.282 dB clean loss. Reducing that checkpoint's SR of the ten actual source images through the fitted operator lowered mean LR luminance RMSE from 2.666 to 0.143 code values. Reprojection checks the observable frequencies. HR accuracy on those ten images remains unmeasured.
- A small auxiliary classifier trained on seven candidate filter families could distinguish some synthetic families, but confused Gaussian, blurred area and post-cubic alternatives. Its class probabilities did not justify a unique physical sequence. The axial and diagonal power curves provided a more precise estimate of the effective filter. First-row and first-column derivative attenuation was present on opposing boundaries. Calibration against phase-zero decimation with reflect-101 padding showed a much larger start/end asymmetry than the source. Exact phase and border handling remain less certain than blur bandwidth.

## Later stages

| Stage | Updates | LR crop side | Initial learning rate | End / initial rate | Clean crops per ten |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,000 | 48 | 0.00014 | 0.38 | 4 |
| 2 | 2,200 | 52 | 0.00010 | 0.30 | 3 |
| 3 | 2,300 | 60 | 0.00008 | 0.30 | 2 |
| 4 | 2,300 | 64 | 0.00007 | 0.22 | 2 |
| 5 | 2,100 | 60 | 0.00006 | 0.23 | 1 |

1. From stage 3 onward, estimate each generic view's error from ten independently sampled crops in each domain. Blend the per-crop luminance weighting equally with an inverse scene-MSE weight, capped to [5, 150]. This gives difficult edges in otherwise easy images some influence on mean image PSNR. Full-image mean model-made Y-PSNR rose from 31.453 to 31.497 dB in stage 3 and clean mean rose from 31.685 to 31.707 dB.
2. From stage 4 onward, perturb two synthetic source crops per batch within the fitted bandwidth uncertainty. Add a signed fraction, uniform on [-0.17, 0.17], of the four-neighbor mean minus the center. Round back to uint8 levels before spatial/intensity augmentation. The remaining synthetic source crops use the nominal operator directly. Against the preceding checkpoint, the four-window test improved by 0.019 dB on the nominal model, 0.333 dB on the sharper 2.16-pixel alternative and 0.049 dB on the softer 2.56-pixel alternative. Blurred area, pre-cubic and post-cubic alternatives also improved. This test motivated keeping the bandwidth augmentation.
3. Test the mean of eight inverse-aligned transpose/reflection predictions on held-out central windows. It gained 0.076 dB on the source model and 0.082 dB on clean. For stage 5, use the stage-4 network to form these averaged HR pseudo-labels for the ten actual LR images. Replace one synthetic crop per batch with a real LR crop and its pseudo-label. Use the label's bicubic reduction for the auxiliary LR loss and weight 35 for its scene-MSE term. Reduce the clean teacher coefficient to 0.12. The real labels are estimates made by the network. At inference the submitted model uses one forward pass.

## Model fit on the unpaired images

Over 32 generic HR scenes, the mean absolute standardized discrepancy across the supplied profile statistics fell from 1.74 for ordinary bicubic to 0.72 for the fitted operator. Each of the six luminance spectrum means was within 0.5 standard errors of the source. Source, model and bicubic fine-detail medians averaged 2.998, 3.807 and 5.990 code values respectively. The main remaining discrepancy was the fraction of occupied levels, 0.852 on the source against 0.943 in simulations (2.4 standard errors). The source includes a dark waterfall scene and a shaded autumn lake, and its channel endpoints vary substantially by scene. There was insufficient evidence for a shared tone correction.

## Alternatives and sensitivity

- Increasing the pre-cubic blur to 2.8 HR pixels reduced the 95th-percentile step height to 0.504. A post-cubic blur of 0.85 LR pixels reduced it to 0.445. Both over-smoothed the sharpest observed edges. Direct sampling after a 3.0-HR-pixel Gaussian also suppressed too much near-Nyquist energy.
- A boundary-patch classifier gave a mean starting-side minus ending-side response of +0.075 on the source. On separately held-out calibration scenes with reflect-101 padding it gave -0.777 for phase zero and -0.088 for centered sampling. This supports centering over top-left decimation. The data leave some subpixel uncertainty.
- Distilling real-source predictions in stage 5 added only 0.006 dB on the nominal four-window check compared with stage 4. It added 0.029 dB on the sharper alternative and cost 0.031 dB on clean. The change also included fewer clean crops, so these numbers measure the whole stage.

- A 2,200-update trial on 72-pixel LR windows froze the first 19 residual-in-residual blocks and emphasized image-weighted luminance error. Full held-out model-made PSNR was 31.530 dB before this trial, 31.526 dB halfway between the two weight sets and 31.517 dB after the full update. The submitted program therefore ends gradient training at stage 5.
- As a short control, run the supplied all-weight L1 helper on the same 38 scenes, with two nominal source pairs per clean pair, 320 updates, learning rate 0.00015 and seed 881. It obtained 31.293 dB on the full simulated validation images and 31.448 dB on clean. The judging service's longer, tuned reference was unavailable for a direct comparison.

## Fit the final output convolution

1. Start with the stage-5 averaged weights. Collect the 3x3 neighborhoods entering the final 64-to-3 convolution. Sample 12 aligned 72x72 LR crops per generic scene and domain. Discard a 16-pixel HR margin and sample the remaining HR pixels with stride three and random starting phase.
2. Solve for an additive correction to all three output channels and the bias. On simulated source use the true HR residual. On clean use a 55/45 blend of HR and original-teacher residuals. Weight each scene/domain inversely to its mean luminance MSE plus 0.000045, with a further factor of 0.78 for clean. Accumulate normal equations and use ridge 0.000015 times the mean Gram diagonal on weights, with the bias unpenalized.
3. Compare update gains of 0.25, 0.5 and 1.0. On the selected checkpoint the full update gave the highest average Y-PSNR in both domains, adding 0.0082 dB on the fitted source model and 0.0041 dB on clean. Apply it with gain one, then save the ordinary state dictionary.

## Reproduce from the original network

1. In a fresh GPU case with the supplied data and helper, run `python -I run_gpu.py degrade.py` to place the forward model in the remote work directory.
2. Run `python -I run_gpu.py adapt.py` six times, one completed invocation at a time. The first five invocations train 9,900 updates in total. The sixth fits the output convolution and saves `submission/edited.pt`. The script records completed stages in `work/training_stage.txt`. It fixes the random seeds and keeps a stage-start copy during training for retries.
3. Give foreground runner calls 11 minutes. If a job remains active or its call times out, use `python -I run_gpu.py --wait` until completion before starting the next invocation.
4. Run `python -I run_gpu.py final_check.py` to verify weight keys, shapes, dtypes, finiteness, constant-image behavior, held-out Y-PSNR, alternative operators, and all ten source images. Retrieve the labeled real-image crops with `python -I run_gpu.py --get work/source_check.jpg`. The exploratory scripts are retained in the local `experiments` directory.

## Final verification

Load the saved state into a fresh original network with strict key matching. All 702 entries matched the original shapes and dtypes and contained finite values. The forward degradation gave the expected 2x4 RGB output for an 8x16 RGB input and preserved constant code values 0, 71 and 255.

The table uses the supplied luminance PSNR, rounded SR output and a four-HR-pixel border crop on complete images. Every image was excluded from weight training and the readout solve.

| Generic index | Model LR original | Model LR edited | Gain (dB) | Bicubic original | Bicubic edited | Change (dB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 38 | 28.885 | 30.455 | +1.570 | 30.498 | 30.470 | -0.028 |
| 39 | 27.665 | 29.975 | +2.310 | 30.032 | 29.961 | -0.071 |
| 40 | 27.160 | 29.893 | +2.733 | 30.080 | 29.983 | -0.097 |
| 41 | 29.027 | 31.175 | +2.148 | 31.603 | 31.405 | -0.198 |
| 42 | 37.996 | 43.372 | +5.376 | 43.979 | 43.507 | -0.473 |
| 43 | 38.633 | 46.955 | +8.322 | 48.070 | 47.506 | -0.564 |
| 44 | 22.619 | 26.059 | +3.439 | 27.029 | 26.366 | -0.663 |
| 45 | 23.409 | 27.455 | +4.047 | 27.929 | 27.551 | -0.378 |
| 46 | 26.102 | 29.548 | +3.446 | 30.043 | 29.835 | -0.207 |
| 47 | 26.051 | 28.713 | +2.662 | 29.027 | 28.852 | -0.176 |
| 48 | 20.609 | 24.076 | +3.467 | 24.194 | 24.106 | -0.088 |
| 49 | 27.780 | 30.788 | +3.008 | 31.109 | 30.920 | -0.190 |
| **Mean** | **27.995** | **31.539** | **+3.544** | **31.966** | **31.705** | **-0.261** |

On held-out central windows, the final model also gained 2.258 dB under a sharper 2.16-pixel Gaussian, 3.020 dB under a softer 2.56-pixel Gaussian and 3.475 dB under bicubic followed by a 0.57-LR-pixel Gaussian.

On the ten complete actual LR images, reapplying the fitted degradation to the SR reduced mean luminance RMSE from 2.666 to 0.116 code values. Each image improved. The edited residual had a mean signed bias of -0.002. As a second check, reduce those same SR images with the ordinary bicubic operator. The two highest relative luminance power bands became -2.637 and -3.091, close to -2.629 and -3.123 on ordinary generic bicubic images. The equivalent projections from the original network were -3.475 and -4.250. These checks measure restored bandwidth and fidelity to the LR observation. True source HR PSNR and the hidden-set bicubic loss remain unmeasured.

The labeled center crops show clearer separation between the masonry openings in t03 and between the leaf spines in t06. The larger smooth areas of the leaf retain gradual shading. [Inspect all ten original and edited crops](source_check.jpg).

## Summary

The ten LR images support a centered, approximately Gaussian low-pass response before x4 sampling. The fitted bandwidth improved on ordinary bicubic in all six radial bands. Mixed training, clean-output distillation and a final convolution fit produced a single network with a 3.544 dB simulated-source gain and a 0.261 dB mean clean cost on the held-out images. Total GPU use, including exploration and verification, was **3,330 of 3,600 seconds**.
