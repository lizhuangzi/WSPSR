# Adapting the x4 network to the new source

## 1. Identify the observation model

1. Reserve generic images 40 through 49 (zero-based, in `R.fit_hr()` order). Use the first 36 for kernel identification and the first 40 for weight training. Use the 20 source LR images as unpaired observations. Crop generic HR dimensions down to multiples of eight from the top left.
2. Compare the source with bicubic reductions. In relative log10 luminance power, the 0.32-0.40 cycles/LR-pixel band averaged -2.615 on the source and -2.251 on 32 generic bicubic reductions. At the highest frequencies, the ordering reversed (-2.965 versus -3.123). An isotropic low-pass filter would miss that reversal. The adjacent-difference means varied by less than 2% across positions modulo eight in each direction. Chroma-to-luma power, channel correlations and energies by 2x2 phase gave little evidence of JPEG blocking, chroma decimation, or a Bayer pattern in the delivered LR.
3. Compute Hann-windowed two-dimensional log power on overlapping 64x64 LR patches. Inverse-transform it to the real cepstrum. Compared with generic bicubic, the source had excess coefficients of +0.337 at lag (1,1) and -0.062 at (2,2), with approximately zero excess at (1,-1). This alternating sequence is consistent with a displaced weaker copy. A fixed diagonal structure is much better identified than its physical cause.
4. On 96 windows per scene, compare predicted alias-folded spectra of Gaussian, line-motion, displaced double-Gaussian, and line-plus-box kernels. Optimize widths, angle, separation and mixing fraction. The best spectral discrepancies were 0.263 for two lobes, 0.267 for an elongated Gaussian, 0.280 for line motion and 0.291 for a line plus box. The spectrum alone barely separated the first two.
5. Test the sign of the displacement on the real LR images. Recursively invert a provisional 75/25 blend with a one-pixel diagonal shift. Using the neighbor down and to the right gave out-of-range RGB on 0.099% of interior pixels, against 0.752% for the reverse direction (one level of tolerance). The signed fourth-order correlations of locally normalized high-pass residuals also preferred that orientation. A symmetric blur could match the power spectrum while missing the sign.
6. Refine two positive, elliptical Gaussian lobes against phase-sensitive statistics. Draw 50 LR patches per source scene and 32 generic HR patches per fitting scene. Form 36 measurements per patch from normalized detail correlations, signed fourth-order correlations, and cepstral coefficients. Fit parameterized, stride-four predictions to source means, giving the differences between the two diagonals additional weight. The weighted discrepancy fell from 0.109 to 0.059. Test translations against the difference between opposite borders, using ratios of local pixel differences in the first two strips to four inner strips. On a 0.5-HR-pixel grid, the lowest discrepancies were near -1 horizontally and -0.5 vertically. Use -0.85 and -0.45 relative to the standard resize center, then refit the lobe parameters. Border extension and absolute sampling phase have appreciably more uncertainty than the diagonal itself.
7. Implement the result in `degrade.py`. Reflect-pad by six HR pixels, cross-correlate each RGB channel with the same normalized 16x16 kernel at stride four, round, clip and return uint8. The first nominal resize center is at (1.5,1.5) HR pixels. The lobe centers are separated by (+4.768,+3.663) HR pixels in (x,y), with relative masses 0.740 and 0.260. The main lobe has marginal standard deviations (0.882,1.154) HR pixels and correlation -0.048, and the displaced lobe has (0.472,0.414) and correlation 0.483. The source supports an effective spatial sampling kernel. Unpaired images cannot determine a unique optical blur, exposure sequence, or intermediate quantizer.
8. Leave colors and tones in the original RGB space. The source had a lower average bright percentile and fewer occupied levels. A pooled spike at level 250 looked like a white-level change, but 28,534 channel samples at 250 came from target 10 alone. Other scenes had white plateaus at 255. The largest observed channel value reached 255 in each radial bin. These observations gave insufficient evidence for a common gain, white ceiling or vignette. The measurements also gave little support for adding independent noise or median filtering.
9. On the first 20 generic scenes, the final synthetic source gave mean absolute standardized difference 0.75 over `R.profile` statistics, compared with 1.09 for bicubic and 0.88 for the initial two-lobe model. The final median-detail noise statistic was 5.06 levels, compared with 4.94 on the targets and 5.79 for bicubic. Remaining mismatches included high percentile (243.3 versus 229.6) and number of occupied levels (95.4% versus 90.6%). The images depict different scenes.

## 2. Edit the weights

1. Start with `R.load()`. In the exploratory edit, train on the first, symmetric-width kernel model and 30% ordinary bicubic pairs. After 1,600 steps, the ten reserved scenes gained 3.62 dB on synthetic-source crops and lost 0.17 dB on bicubic crops. Re-degrading the outputs on three patches from each real source image improved LR consistency from 36.13 to 41.18 dB. The initial model still underpredicted the correlation of diagonally adjacent details (0.067 versus 0.147). Refit the observation model and restart final training from the original network.
2. Make source pairs from all eight flips/transpositions of each training HR image. Apply the source model *after* orienting the HR image so that the ghost always points the observed way. Keep ordinary bicubic pairs from the same 40 images. Hold out whole scenes across every orientation.
3. Train all original parameters using fused Adam, FP16 autocast with dynamic gradient scaling, and gradient norm clipping at 1. Each ten-patch batch contains eight source patches and two bicubic patches. Use per-patch luminance RMSE (75%) and RGB L1 (25%), omitting eight HR border pixels. Add a luminance loss against the original network on bicubic inputs, and a source consistency term weighted 0.08 comparing the continuously re-degraded prediction with the LR observation. The teacher protects ordinary-input behavior, while the consistency term rewards retaining the measured source samples.
4. For each stage, cosine-decay the learning rate to 12% of its peak. Stage one uses 3,000 steps, 40x40 LR patches, a peak rate of 0.00013 and a teacher weight of 0.20. Stage two uses 3,200 steps, 48x48 patches, a peak rate of 0.00007 and a teacher weight of 0.18. From stage two onward, multiply each ordinary patch's teacher penalty by 0.030 divided by the original teacher-to-HR RMSE, clipped to [0.65,2.75]. This gives easy bicubic patches greater protection. Stage three uses 2,600 steps, 56x56 patches, a peak rate of 0.00004 and a teacher weight of 0.20. Each subsequent stage starts from the best eligible saved checkpoint. `adapt.py` specifies the RNG seeds.
5. Evaluate at step 80 and each quarter of a stage. For each held-out scene pool squared luminance errors from five distributed 80x80 LR patches, then calculate its PSNR. Retain an improved mean synthetic score only when the mean bicubic change is above -0.70 dB and the tenth percentile is above -1.30 dB. For example, the first 80-step checkpoint of the revised model gained 4.55 dB on source-like input but lost 1.35 dB on bicubic and was discarded. Save eligible weights with `R.save`.

6. For the last stage, rank 4,096 random ordinary training patches by the ratio of edited to original luminance MSE, with a one-level squared-error floor. Keep the highest quarter per scene. At every other step draw one of the two ordinary patches from this set. Average the trainable weights exponentially, moving 2.5% toward the current weights every five steps, and validate the averaged weights.
7. Try a final regularized least-squares correction to the last 3x3 convolution. On 768 training patches sample 512 interior HR locations per patch. Regress the luma residual on the existing last-layer input features and an intercept, weighting by inverse patch RMSE. For ordinary pairs the target is halfway between HR and the original model prediction. Apply the same correction to R, G and B so the chroma differences are preserved. Use a ridge of 0.003 times the mean Gram diagonal on the weights. Test half and full strength, requiring more than 0.01 dB synthetic gain, less than 0.06 dB further average bicubic loss, and the existing clean guard.

## 3. Reproduce the edit

From a fresh GPU case with the supplied original network and images, upload the sampler and run the three stages from this local case folder. Each invocation uses the runner's 11-minute wait. If a call returns while the job is queued or running, finish that job with `python -I run_gpu.py --wait` before submitting the next line.

```powershell
python -I run_gpu.py degrade.py
python -I run_gpu.py adapt.py
python -I run_gpu.py adapt.py
python -I run_gpu.py adapt.py
```

The sampler upload places the importable module in the worker's `work` directory. The trainer reads `work/adapt_next_stage.txt` there, starting at zero when absent. It restarts Adam at each stage and saves the selected state directly to `submission/edited.pt`. The third invocation runs the output calibration and final checks. A further invocation repeats the checks on the saved weights. For the original run the sampler and stage code were uploaded together in worker scripts. The parameters in the delivered sampler are the recorded parameters used for training. The worker logs for `measure.py`, `spatial.py`, `first_fit.py`, `identify.py`, `boundary.py` and `refined_train.py` contain the exploratory measurements.

## 4. Check the saved result

1. Reload the 67,004,468-byte state dictionary strictly into a fresh original network. Every key, tensor shape and dtype matched, and every parameter was finite. Use FP32 inference for full-image PSNR, with 160-pixel LR tiles and 32-pixel context on each side. A direct versus tiled prediction differed by at most 0.000106 on a 128x192 LR crop in unit-range RGB. Use `R.psnr_y` on the assembled image with its standard four-HR-pixel border crop.
2. Measure all ten reserved full images. The five-crop validation selected checkpoints from these scenes. Full-image scores were computed after selection. Differences below use unrounded PSNR.

| Input | Original mean Y-PSNR | Edited mean Y-PSNR | Mean change | Individual changes |
|---|---:|---:|---:|---:|
| Fitted source pipeline | 24.304 dB | 30.930 dB | +6.626 dB | +5.048 to +12.306 dB |
| Ordinary bicubic | 32.306 dB | 31.962 dB | -0.344 dB | -0.763 to -0.060 dB |

| Generic image | Source change (dB) | Bicubic change (dB) |
|---:|---:|---:|
| 40 | +5.048 | -0.107 |
| 41 | +5.521 | -0.089 |
| 42 | +7.933 | -0.438 |
| 43 | +12.306 | -0.316 |
| 44 | +6.961 | -0.699 |
| 45 | +5.083 | -0.607 |
| 46 | +7.007 | -0.763 |
| 47 | +5.244 | -0.159 |
| 48 | +5.516 | -0.060 |
| 49 | +5.641 | -0.203 |

3. Compare independent model-made LR images from these ten scenes with the actual source. Relative luminance log power in band 3 was -2.219 versus -2.216 on the targets. Band 6 was -2.905 versus -2.965. Fine noise was 4.79 versus 4.94 levels. The ten generic images still had a higher bright percentile (247.2 versus 229.6) and stronger red-green fine-detail correlation (0.944 versus 0.898).
4. Test forward consistency on three 88x88 patches per real source image. Reapply the fitted sampler to rounded SR output and compare with the observed LR, excluding six LR border pixels. The mean full-range luminance consistency PSNR rose from 32.87 to 54.43 dB. Every source image improved, by 18.45 to 24.57 dB. Mean output RGB level differed from the observed LR mean by -0.17 of an 8-bit level. Consistency measures agreement with the fitted pipeline. Actual target HR PSNR requires paired evaluation.
5. Check the artifact independently of reapplying the fitted kernel. On three other patches per scene, bicubic-reduce the SR result and remeasure the difference between the (1,1) and (1,-1) log-power cepstral coefficients. On real targets it was 0.331 on input, 0.330 after original SR and -0.017 after edited SR (standard error 0.032). On generic held-out scenes, the edited result was -0.001 and the known clean bicubic reference was 0.027. The positive source signature was present across all nine sampled regions and in all three color channels before restoration.
6. The 2,600-step averaged checkpoint was retained. The last-layer least-squares correction changed synthetic crop PSNR by -0.003 dB at half strength and -0.010 dB at full strength. Both candidates were discarded. Other unsuccessful approaches included using ordinary bicubic for the source, selecting a symmetric line blur from spectral fit alone, reversing the displaced contribution, and selecting the early aggressive fine-tuning checkpoints.

7. Import the delivered modules in the GPU case. The sampler reproduced the training version byte for byte on all ten held-out scenes and passed uint8/shape checks down to 8x8 HR input. On a separate set of validation crops, translate the sampling window by one HR pixel in each cardinal direction and retain the same HR label. The nominal mean gain was 6.39 dB. Gains were 4.05 and 3.30 dB for the two vertical perturbations and 4.65 and 2.65 dB for the horizontal perturbations. Registration matters, and the improvement survived all four perturbations.

## Summary

The most identifiable source change was a fixed diagonal displaced contribution. Fitting its direction, asymmetry and sampling phase enabled an 8,800-step weight edit using synthetic pairs and bicubic teacher supervision. The saved network gained 6.63 dB on full source-like held-out images, lost 0.34 dB on full bicubic images, and removed the measured diagonal signature on the real inputs. The physical pipeline and real HR accuracy remain uncertain. The runner booked **2,144 of 3,600 GPU seconds**, including exploratory and verification calls.

