# Source-specific x4 super-resolution

## Reproduce the delivered weights

From the case folder, run the following commands in order. The first makes the observation operator importable on the GPU. The second starts from the original weights and runs all three stages. The third reloads the saved state dict and measures complete frames. If a training call times out at eleven minutes, run `python -I run_gpu.py --wait` before proceeding.

```powershell
python -I run_gpu.py degrade.py
python -I run_gpu.py adapt.py
python -I run_gpu.py check_final.py
```

## Identify the source operator

1. Use the ten RGB observations in filename order. Use generic images 0 through 37 for synthesis or diagnosis. Reserve 38 through 49 for reconstruction checks. Crop generic images at the bottom and right to multiples of eight. All measurements and learning run through the supplied GPU runner.
2. Start with the supplied bicubic operator. Compare channel ranges, 2-pixel phases, eight gradient phases, radial spectra, high-pass RGB correlations and patchwise Fourier phase between channels. There is no consistent block boundary, Bayer phase or RGB displacement. One scene has a large red displacement that the other nine do not share. Smooth regions have sub-code-value fine detail and several contain constant patches. These observations offer little support for strong added noise, JPEG at the LR scale or channel-specific filters.
3. Measure **direction before averaging over angles**. Use windowed textured LR patches and compare power near 0.47 cycles/pixel with power in a lower band along the same axis. Horizontal minus vertical log-power ratios were negative in all ten images, ranging from -0.22 to -0.49. In the bicubic generics the ratios were predominantly positive or near zero. The signed diagonal difference localizes the strongest attenuation about 22 degrees from horizontal, toward increasing row and column.
4. Fit an effective point-spread function using generic HR patches. For 36 generic images and all ten targets, window 48-pixel LR patches, take median log-band power, and subtract the low-frequency value separately at each angle. Fit the width, angle and a nuisance radial spectral slope across 12 directions and radii through 0.62 cycles/pixel. The Gaussian fit gave standard deviations of 2.02 and 1.35 **HR pixels** and angle 21.9 degrees. Log-power RMS residual was 0.040. A line convolved with a Gaussian scored 0.040 as well, and a Gaussian followed by area averaging scored 0.040. A bicubic prefilter plus directional blur scored 0.065. These measurements identify the effective directional bandwidth more precisely than the physical filter family.
5. Prefer the single elliptical Gaussian. Evaluate it on a 16 by 16 grid centered at the middle of each 4 by 4 HR cell, normalize to unit sum and sample once per cell. Reflect at the image boundaries. Edge-gradient ratios at the four boundaries are compatible with centered sampling. They constrain the sampling phase weakly. A search for a JPEG phase carried from HR did not settle the offset.


## Estimate the photometric response

6. The target median of per-image RGB means was 82 codes, compared with 116 for the bicubic generics. Night scenes and shaded forest occupy several target frames. Mean brightness alone is weak evidence. I also measured curvature of RGB mixtures across short edges. A tangent estimate of extra log-response curvature at one-pixel spacing had a median of 0.268 on the target scenes, 0.065 on generic identity controls, and 0.266 on controls darkened with a 1.25 power. Longer spacings were more scene-dependent. Highly correlated channel-detail slopes also favored some darkening, with substantial differences between images.
7. For an independent check, train a small diagnostic CNN only on the first 28 generic scenes, with random known powers and exposure/color perturbations. On ten other generic scenes the mean predicted log exponent was -0.041, 0.055 and 0.127 for true exponents 1.00, 1.22 and 1.45. The target mean was 0.022, between the first two controls. Individual predictions overlap greatly. This diagnostic never contributes weights to the SR model.
8. Look for a common integer lookup table by comparing high-pass value histograms against quantized response curves. On generic controls, applying and rounding a 1.30 power *before* filtering produced a correlation of 0.63 with that curve. The source gave a weaker peak of 0.19 at 1.3005 in moderately smooth regions, with different optima in the individual RGB channels and the smoothest regions. Neither this test nor the color-line tests identify an exact exponent. Use a conservative floating-point exponent of **1.20** on normalized RGB after filtering, then round once to uint8. The order of the tonal operation is less certain than the directional blur. Overall exposure, extra channel gains and added noise have no separate corrections.

## Edit the network

9. Start from the supplied 16,697,987-parameter model. Use generic HR images 0-37 as paired supervision. Sample HR patches at arbitrary pixel origins and apply one of eight rotations/reflections before simulating the source so its optical axis stays fixed. In 65% of batches, perturb original exposure, response and channel gains before both LR operators. Crop a three-LR-pixel margin after synthesis. The fast valid bicubic convolution matched the supplied resize exactly on the checked interior crop.
10. In the first two stages, each supervised batch contains five clean bicubic and seven simulated source pairs. Update all RRDB parameters with Adam. For the supervised interior loss, combine per-patch luminance RMS (weight 0.72) with mean absolute RGB error (0.28). The clean branch also matches a frozen original network, with higher weight where the original has low HR error. A training-only 1 by 1 classifier on pooled trunk features learns the input domain using soft labels 0.03 and 0.97 and loss weight 0.008. Remove the classifier and its hook before saving. The delivered network has the original inference graph.
11. Train 1,400 steps on 48 by 48 LR patches at an initial learning rate of 0.00009, then 2,100 steps on 64 by 64 patches at 0.00005. Restart Adam for the second stage. Use cosine decay to 14% of each initial rate, gradient norm limit 1, mixed precision and a running parameter average with interpolation weight 0.018 after warmup. Save intermediate weights every 500 updates and at step 100. Use the averaged weights at the end of each stage.
12. A 600-step pilot with exponent 1.22 and a weaker clean constraint gained 5.39 dB on modeled validation crops but lost 1.45 dB on bicubic crops. A 1.16 trial with a stronger clean anchor cut the crop loss to 0.40 dB. Full-image checks exposed a loss of 0.83 dB, including 5.65 dB on an image where the original exceeded 48 dB. About 81% of that image's excess squared error lay in regions with local LR standard deviation from 2 to 12 codes. In response, the second stage includes oversampled versions of training scenes, distils to the patch border, increases the maximum weight for low-error patches, and penalizes the largest weighted clean deviation in the batch.
13. In the second and third stages, add two unpaired crops per batch from source images 0, 1, 2, 4, 5, 6, 7 and 9. Permit a 180-degree rotation. Reapply the continuous forward operator to their SR outputs, subtract a local 7 by 7 mean from the LR residual and penalize absolute deviations above half a code. The weight is 0.22. This gives the true observations a spatial consistency constraint with reduced dependence on the tone estimate. Images 3 and 8 were reserved from this loss.



14. After two stages with the selected exponent, full-frame clean PSNR was 0.75 dB below the original. One smooth photograph lost 5.44 dB. In that scene, 88% of the excess squared error appeared at HR luminance from 160 to 220. To train for this failure mode, mine difficult bicubic examples exclusively from the 38 training rasters. For each image, score 18 candidates in each of five families. These cover original crops, previously enlarged crops, anisotropically enlarged and oblique crops, oblique low-contrast crops, and low-contrast crops at native resolution. Compare student and original output in local 32 by 32 HR blocks, relative to the original's HR reconstruction error. Retain three candidates per image and family, for 570 examples.
15. Finish with 1,500 steps at 0.000028 on 64 by 64 LR patches. Use six simulated source pairs, six bicubic pairs (three from the mined bank), and two unpaired real crops per update. Add locally normalized teacher error and a penalty on the largest local deviation to the clean loss. The actual run resumed from the verified two-stage state dict. The default entry point starts from the original weights, performs the same mining and runs all three stages.

## Checks and rejected alternatives

16. Use all pixels of each of the 12 reserved scenes for the primary PSNR check. Run both networks on whole LR frames in float32. Use the supplied luminance coefficients, output quantization and four-HR-pixel border. Average the per-scene decibel values. Compare ordinary inputs against the full original HR rasters and source simulations against the corresponding multiple-of-eight rasters. The crop tests used during training are supplementary.
17. On the actual ten observations, reapply the forward model to the quantized SR output. Measure per-image luminance RMS and signed mean in 8-bit units, and inspect matched crops of the original and edited outputs. This tests measurement consistency. Only the synthetic and bicubic pairs have HR references.
18. Check the tonal assumption separately by holding the spatial filter fixed and changing only the forward exponent on reserved scenes. Check orientation sensitivity on clean crops at four rotations. Strictly load the saved state dict into a freshly loaded original architecture and check every stored tensor for finite values.

Raw radial spectra masked most of the directional effect. Axis-conditioned spectra were more discriminating. Plain area or unfiltered point sampling produced overly sharp generic edges, and an isotropic extra blur could not account for the signed diagonal differences. The per-channel displacement estimates, phase tests and histogram searches did not justify an extra registration, compression or discrete color-remapping stage. A local color-line fit frequently hit the endpoint of its exponent search even on known synthetic controls. I discarded it as an exponent estimator.



## Measured results

The mean horizontal-minus-vertical spectral gap on the ten real inputs was -0.348 log-power units. On previously unused generic scenes the forward model gave -0.338 and bicubic gave -0.015. All ten real inputs and all twelve held-out model outputs had the same sign.

| Generic image (zero-based) | Bicubic Y-PSNR change, dB | Modeled-source Y-PSNR change, dB |
|---|---:|---:|
| 38 | -0.091 | +4.046 |
| 39 | -0.027 | +5.160 |
| 40 | -0.308 | +4.780 |
| 41 | -0.320 | +3.707 |
| 42 | -0.290 | +3.505 |
| 43 | -1.319 | +10.138 |
| 44 | -0.544 | +2.382 |
| 45 | -0.203 | +2.731 |
| 46 | -0.182 | +4.290 |
| 47 | -0.156 | +3.934 |
| 48 | -0.009 | +2.259 |
| 49 | -0.171 | +5.897 |
| **Mean** | **-0.301** | **+4.402** |

Mean full-frame Y-PSNR changed from 31.970 to 31.668 dB on bicubic input and from 25.490 to 29.892 dB on simulated source input. The mean bicubic loss leaves 0.70 dB of margin on these images. The worst individual loss was 1.32 dB. The four clean crop rotation tests lost 0.15 to 0.19 dB in mean PSNR.

Mixing 25%, 50% or 75% of the third-stage weights with the second-stage weights raised simulated-source scores slightly. The worst clean loss rose to 5.18, 4.76 or 3.68 dB, respectively. I retained the full third-stage average. The edit shares full-network Adam optimization with the scripted reference and adds clean teacher targets, blur classification, real-image spatial consistency and hard clean examples. I did not measure a head-to-head score against the external reference.

| Real LR, t00 through t09 | Mean per-image luminance RMS after re-degradation, 8-bit units |
|---|---:|
| Original network | 12.604 |
| Edited network | 0.952 |

The ten edited RMS values in image order were 0.95, 0.50, 0.88, 2.64, 1.14, 0.67, 0.62, 0.63, 0.66 and 0.83. The mean signed error was +0.15 codes. Image 3, one of the two reserved from the real-image loss, had the largest residual. The SR output brightened the ten observations by 12.29 luminance codes on average.

| Forward exponent at the fitted blur | Original crop Y-PSNR, dB | Edited crop Y-PSNR, dB |
|---|---:|---:|
| 1.00 | 28.990 | 25.405 |
| 1.10 | 27.322 | 28.272 |
| 1.20 | 25.001 | 30.021 |
| 1.30 | 23.107 | 28.222 |

The tone estimate matters. A source with this blur and an identity response would lose 3.59 dB on the stress-test crops. The real LR consistency check cannot establish the true exponent or true source HR PSNR. The saved state dict reloaded strictly into the original architecture with all 702 tensors finite and 16,697,987 parameters.

The upper row shows the original network and the lower row shows the final edit, in matching crops from t00, t02, t03, t04 and t08. The bird's eye ring and the reptile's scale boundaries are more distinct in the edited output. Fine interior detail in the distant stonework remains ambiguous.

![Original and edited SR outputs for five matching source crops](final_crops.png)

## Summary

The strongest source signature is an oblique blur before x4 sampling. The fitted bandwidth and direction transfer to held-out scenes. The 1.20 tone exponent is a less certain estimate. The final three-stage edit gained 4.40 dB on held-out source simulations, lost 0.30 dB on ordinary bicubic input, and reduced real-image re-degradation RMS from 12.60 to 0.95 luminance codes. The GPU copy of `submission/edited.pt` was verified at 67,004,468 bytes. Total usage, including diagnostics, training trials and final verification, was **2,222 of 3,600 GPU seconds**.
