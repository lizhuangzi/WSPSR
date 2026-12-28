# Source adaptation of the x4 RRDB network

## 1. Fit the observation model

1. Read the 20 source LR images with `R.targets()`. Reserve generic HR indices 38 through 49 (zero-based, sorted in `R.fit_hr()` order) for validation. Crop generic HR dimensions down to multiples of eight. Use the earlier generic images to compare distributions across scenes.
2. Start with the network's native antialiased bicubic downsampling. On the first 24 generic scenes, high-frequency chroma relative to luminance averaged -1.135 in log power, versus -0.215 on the source. Red/green and green/blue fine-detail correlations were 0.919 and 0.893, versus 0.493 and 0.482. The source had *less* luminance power in intermediate frequency bands. These findings suggest both smoothing and an extra source of independent fine-scale RGB variation.
3. Estimate noise by separating 8 x 8 LR tiles by mean intensity. Keep tiles whose four quadrant means have standard deviation below three levels. Measure the RMS of the orthonormal diagonal Haar coefficient on disjoint 2 x 2 groups. Across source images, median estimates in five brightness intervals were 7.00, 7.27, 7.04, 7.02 and 6.95 on the 8-bit scale. Texture can inflate this estimate. In a separate flat-tile check, the source's pixel residual kurtosis was 3.04. Clipped additive Gaussian noise with SD 7 is a close approximation. The near-constant variance supports placing noise after spatial filtering and resampling.
4. Fit the width of the spatial response. For isolated strong LR edges along rows and columns, divide the largest central one-pixel transition by the contrast between endpoint plateaus nine pixels apart. Use ten-pixel windows. Require endpoint contrast above 60 levels in magnitude and a range below 16 within each three-pixel flank. The central difference must exceed both adjacent differences in magnitude and have a signed ratio between 0 and 1.3 to the end contrast. Compare median and upper quantiles with the same measurement on blurred, downsampled, noisy generic images. Also compare five luminance spectrum bands. Test Gaussian preblur SDs 0.35, 1.0, 1.6, 2.2, 2.8, 3.5 and 4.2 HR pixels. At 1.6, simulated horizontal slopes at the 50th/85th/97th percentiles were 0.434/0.617/0.762, against 0.401/0.579/0.738 observed. At 2.2 they were 0.402/0.551/0.686. For each candidate, score the mean absolute error of six edge quantiles divided by 0.07, plus half the mean absolute difference of five log spectrum bands divided by 0.15. The coarse score favored 1.6. Its middle frequency bands still had excess power, and the fine RGB correlations remained slightly high. Interpolate to 1.8 for the final fit.
5. In `degrade.py`, convolve each HR RGB channel with the same separable Gaussian (SD 1.8 HR pixels, radius 6, replicate padding). Resize x4 downward with centered, antialiased bicubic interpolation. Add independent Gaussian noise of SD 7 to each LR sample, round and clip to uint8. A generator seeded by the central HR pixel makes each input reproducible. The blur amount describes the combined spatial response. The exact optical kernel, how the source divided filtering between stages, and its subpixel sampling origin are uncertain.
6. Check alternative explanations. No consistent eight-pixel jump in adjacent differences appeared across the 20 images. The two-pixel phase energies were close, and cross-channel angular spectra showed similar attenuation in horizontal, vertical and diagonal directions. There was little evidence for prominent JPEG blocks, a Bayer-like phase pattern or fixed directional motion. After averaging 6 x 6 LR neighborhoods, source neutral highlights averaged RGB (212.1, 212.9, 211.9), compared with (213.9, 213.6, 213.9) in simulation. Different scenes had very different endpoints, with several reaching near both black and white. The lower average target brightness alone cannot identify a global tone curve. Keep the identity color and tone mapping.

## 2. Make pairs and edit the weights

7. Use the first 38 generic scenes as paired training material. Keep the full-resolution image or resize it with antialiased bicubic interpolation before treating it as HR. Compute each source LR mean with `degrade._observe`. Cache the mean at half precision and add fresh independent noise of SD 7 to every source training crop before rounding and clipping. This samples the observation distribution in `degrade.py` repeatedly. Make ordinary pairs with `R.bicubic(hr)`. Flip and transpose HR and LR together, since the fitted blur is isotropic. Draw scenes and scales uniformly from the cached bank.
8. As a pilot, use the 1.6-pixel blur estimate and run the supplied `R.finetune` on all weights for 120 steps (Adam, initial rate 0.00008, seed 471, two model-made pairs for each ordinary pair). Save an early usable state dict. Every held-out scene gained on simulated source crops, but two scenes lost 1.19 and 1.86 dB on clean crops. Start the final fit again from the original network with the refined kernel, a frozen copy of that network as a clean-input teacher, and an explicit clean-output loss.
9. Optimize all existing layers. For each sample, compute RGB mean absolute error and luminance RMS error, using weights 0.299, 0.587 and 0.114 and a numerical floor of 0.00001 inside the square root. Use 0.4 times the RGB error plus 0.6 times the luminance RMS, averaged over patches. Add 0.18 times the mean absolute difference from the teacher on the clean examples. Crop 12 HR pixels at training patch borders to reduce padding effects. The per-patch RMS gives difficult textures and smooth scenes a more balanced contribution than pooling all squared errors together.
10. Use Adam, mixed-precision convolutions, dynamically scaled gradients, norm clipping at 0.8, and cosine rate decay to 12% of the initial rate after a short warmup. Update an exponential moving average every four steps, moving it 5.5% toward the live network after the initial running-average period. Score this average at steps 120, 600, 1200, each multiple of 1800 and the stage endpoint. Save improvements in mean source-crop PSNR only when the mean ordinary-crop loss stays below 0.68 dB. Inspect the individual clean scores and evaluate the saved checkpoint on whole images.
11. Stage 1 uses 2,600 steps, LR crop size 48, four clean samples in a batch of 12, HR scales 1 and 0.78, initial rate 0.00012 and seed 7321. Stage 2 continues from the selected stage-1 weights, resets Adam and the moving average, and uses 4,200 steps, 56-pixel LR crops, three clean samples per batch, scales 1, 0.87 and 0.67, initial rate 0.00009 and seed 7322. The larger crop gives the model more context for telling fine scene structure from independent noise.
12. In stage 3, weight luminance error by scene to more closely match the whole-image PSNR criterion. For each training scene at scales 1 and 0.82, estimate the starting luminance MSE on a 4 x 4 grid of 56-pixel LR crops, separately for source and bicubic input. Floor this estimate at (3/255) squared. Train for 2,000 steps with seed 7324, initial rate 0.000035, three clean examples per batch of 12, and fresh source noise. The supervised loss is 0.30 times RGB MAE, plus 0.25 times luminance RMS, plus 0.45 times 0.025 times the patch luminance MSE divided by its scene MSE. Keep the same teacher term. This gives a patch from an otherwise easy image the weight appropriate to its contribution to that image's PSNR. Compare steps 1,200 and 2,000 by full-image source PSNR. Require the mean clean loss to stay under 0.65 dB and the real LR risk on seven reserved targets to stay within 0.15 squared levels of the starting checkpoint.

## 3. Verify the model and the selected state dict

13. Compare the final simulator on 32 generic fit scenes with the 20 real LR images using `R.compare`. Mean absolute standardized discrepancy fell from 2.75 for plain bicubic to 0.80. The six luminance spectral discrepancies were all within one standard error. High-frequency chroma relative to luminance was -0.264 in simulation and -0.215 on the source. The largest remaining discrepancies included the number of occupied levels and red two-pixel phase energy. In low-texture, midrange target blocks the median RGB diagonal-Haar SDs were 7.02, 6.95 and 6.91, the three pairwise channel correlations ranged from 0.004 to 0.008, and kurtosis was 3.005. These measurements support the independent Gaussian noise approximation.
14. For fast checkpoint selection, sample three 96 x 96 LR windows per held-out generic image at fixed fractional positions. Drop a 24-pixel HR border around each prediction. For the final comparison, reconstruct each entire image using LR tiles of up to 192 x 192 with up to 28 pixels of surrounding context. Assemble the HR output before computing `R.psnr_y`, which rounds to 8-bit output and excludes four HR border pixels. Average dB across the 12 scenes. Whole-image scores give a different weighting to smooth and textured regions than averaging the crop scores.
15. For each real target, take a central 128 x 128 LR crop and estimate the clean LR signal by passing the predicted HR through the noiseless forward operator. For a Gaussian observation, per-pixel risk is the squared observation residual plus twice the noise variance times the estimator divergence, minus the noise variance. Use a centered finite difference with a shared normal probe and half-level perturbations. Evaluate interior samples between levels 21 and 234. Quantization, clipping, masking and forward-model uncertainty make this an approximate LR error measure. True source HR PSNR cannot be measured with these data. The ordinary residual RMS can increase when the model correctly removes noise.

## Results

The final state dict loaded strictly into a fresh copy of the original network. The 2,600-step checkpoint was selected in stage 1, the 3,600-step checkpoint in stage 2, and the 2,000-step checkpoint in stage 3.

| Network | Simulated source PSNR-Y (dB) | Ordinary bicubic PSNR-Y (dB) |
|---|---:|---:|
| Original | 26.343 | 31.966 |
| Stage 1 | 29.276 | 31.839 |
| Stage 2 | 29.365 | 31.853 |
| Final, reloaded from disk | **29.372** | **31.859** |
| Final mean change | **+3.029** | **-0.107** |

The complete held-out images had the following changes relative to the original network.

| Generic image index | Simulated source (dB) | Bicubic (dB) |
|---:|---:|---:|
| 38 | +0.961 | -0.007 |
| 39 | +1.070 | +0.003 |
| 40 | +1.607 | +0.011 |
| 41 | +2.845 | -0.051 |
| 42 | +8.851 | -0.201 |
| 43 | +9.166 | -0.193 |
| 44 | +2.010 | -0.327 |
| 45 | +2.386 | -0.173 |
| 46 | +2.016 | -0.210 |
| 47 | +1.880 | -0.086 |
| 48 | +1.573 | +0.045 |
| 49 | +1.984 | -0.096 |

The fixed-crop mean changes were +4.362 dB on simulated source input and -0.124 dB on bicubic. Substituting blur widths of 1.4 and 2.2 HR pixels in the test generator gave crop gains of +3.540 and +4.037 dB respectively. The worst full-image clean loss was 0.327 dB. The larger hidden benchmark remains unmeasured.

On the 20 real target crops, estimated mean RGB risk in squared 8-bit levels fell from 32.10 to 10.92 and improved for every image. It fell from 35.50 to 10.80 on the seven reserved from the exploratory self-supervised run. The final noiseless projection had residual RMS 6.16 levels and mean bias -0.31, compared with 5.16 and -0.21 for the original network. This is consistent with leaving more of the observed noise out of the reconstruction while preserving local brightness.

## Experiments excluded from the delivered training recipe

- Plain bicubic missed both the noise and the spatial response. Adding the measured noise with near-zero preblur left excess power in all five fitted bands. Widths at or above 2.8 HR pixels made edge transitions too shallow. The 1.6-pixel coarse fit improved mean absolute profile discrepancy to 1.00 on 32 fit scenes, and the 1.8-pixel refinement lowered it to 0.80.
- The short stock fine-tuning pilot had sizeable clean-image outliers. Adding the clean teacher term and selecting averaged weights reduced the worst clean loss across the 12 stage-1 full images to 0.40 dB.
- I tried direct self-supervision on real images after stage 2. Train on the 13 targets whose zero-based index is not divisible by three. Reserve the other seven from these gradient updates. Add a Gaussian risk loss on two real patches per step, using a two-level finite difference, five-pixel LR border, local means between 20 and 235, and a weight of 0.22 after scaling by 8/255. The 3,000-step run at initial rate 0.000045 reduced the synthetic source-crop gain from 4.35 to 3.81 dB. Earlier checkpoints also failed to exceed the starting score. I retained the supervised weights. The final training recipe uses the target images for diagnosis and checks only.
- I tested a ridge solve for the last convolution on 180 batches of eight training crops, sampling 640 interior output pixels per crop. The regression weights were inverse crop MSE, floored at (3/255) squared. Ridge strength was 0.0004 relative to the mean Gram diagonal. The same luminance correction was applied to all three outputs. At 35%, 70% and 100% of the fitted update, the source-crop changes were +0.0009, -0.0004 and -0.0026 dB. None cleared the 0.001 dB improvement threshold.

## Reproduce the saved network

In a fresh GPU case, upload the observation function first. Then run the adaptation entry point three times, allowing each stage to finish before starting the next.

```powershell
Set-Location -LiteralPath '<project>\editor\sr_mq\case_919f'
python -I run_gpu.py degrade.py
python -I run_gpu.py adapt.py
python -I run_gpu.py adapt.py
python -I run_gpu.py adapt.py
```

If the relay reports an unfinished job, use `python -I run_gpu.py --wait` until that job exits. Each invocation of `adapt.py` advances one stage using `work/adapt_completed_stage.txt`. The last stage verifies the saved state dict and prints the full-image, target-risk and blur-sensitivity checks. An additional invocation after completion runs verification only. The entry point uses `R.save` to write `submission/edited.pt` in the GPU case. Inference uses the original network architecture with its edited weights.

## Summary

The 20 images support moderate isotropic blur and independent RGB noise of about seven levels after x4 resampling. The final supervised weight edit improved all 12 held-out source simulations, with a mean gain of 3.03 dB and mean bicubic loss of 0.11 dB. The estimated noiseless-LR error also fell on all 20 real inputs. The entire investigation used 3,258 of the 3,600 GPU seconds.

