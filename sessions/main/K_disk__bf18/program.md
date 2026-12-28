# Source adaptation of the 4x RRDB network

## 1. Estimate the image formation model

1. Keep the last 12 of the 50 sorted generic scenes out of the fit. Crop generic images at the bottom and right to multiples of eight. Compare the 20 source LR images with bicubic reductions of different generic scenes. Use one summary per scene so a large or highly textured image cannot dominate the comparison.
2. Measure Hann-windowed luminance power relative to the 0.02-0.08 cycles/LR-pixel band. Source means for the six successively higher bands were -1.00, -1.64, -2.15, -2.60, -3.08 and -3.78 log10 units. For the first 32 generic bicubic images they were -0.96, -1.50, -1.91, -2.25, -2.63 and -3.12. The discrepancy grows toward the corner of the spectrum. The mean horizontal-to-vertical detail ratio differed by only 0.06 log10 units.
3. Compare Gaussian prefiltering at 1.0, 1.5 and 2.0 HR pixels followed by antialiased bicubic. Use both spectra and near-axis edges. For the 30 fit scenes, at 1.0 the two highest bands still exceeded the target by 0.25 and 0.34 log10 units. At 2.0 they fell below it by 0.38 and 0.57. At 1.5 the residuals were -0.01 and -0.05. In three-row averages across isolated monotone steps, the median scene's 98th percentile fraction of step height in one horizontal difference was 0.615 for the source, 0.725 for bicubic, and 0.625 for the 1.5-pixel model. Vertical values were 0.547, 0.674, and 0.599. These measurements support moderate extra blur. They give weaker evidence about its exact shape.
4. For a first trial, model the effective blur with a normalized, isotropic Gaussian of standard deviation 1.45 HR pixels. Follow it with separable antialiased Keys bicubic downsampling at the usual half-pixel centers. Use reflected boundaries, preserve floating-point values between filters, then round and clip each output channel to uint8. An area downsample after a 1.7-pixel Gaussian also came close to the source spectrum. Blur shape, its physical position in the real pipeline, and absolute sampling phase are uncertain. The cascade specifies a reproducible effective kernel.
5. Check alternatives before adding color or noise processing. All 256 codes occurred in each source RGB channel across the set. Red and green two-pixel phase imbalances were 0.017 and 0.019 log10 units versus 0.017 and 0.017 for ordinary bicubic. Source mid- and high-band chroma/luma power differences from bicubic were about 0.1 log10 units or less. Individual source image intensity ranges varied widely, and one image dominated the neutral highlight peak near 250. These observations did not establish a shared tone curve, clipping threshold, chroma subsampling step, mosaic, or final additive noise floor. The model applies the same unit-gain filter to each RGB channel.


## 2. Check the first edit and revisit the filter

1. Start from the pretrained weights. Make both source-model and ordinary bicubic examples from the first 38 generic HR images. In the initial Gaussian trial, train all network parameters for 450 Adam updates with 8 source patches and 4 bicubic patches per batch. Continue for 1,500 updates with a 9-to-3 mixture. The first trial gained 1.90 dB in held-out model-made crops and lost 0.35 dB on bicubic crops. After the continuation those changes were +1.98 and -0.30 dB.
2. Examine 80-pixel windowed tiles across the actual LR images. Compare median log power at several horizontal and vertical frequencies after normalization near (0.225, 0.225) cycles per pixel. In the target set the horizontal and vertical Nyquist-axis bins were -0.63 and -0.62, and the corner was -2.61. The Gaussian simulation gave -1.00, -0.87 and -2.35. Radial averaging hid this discrepancy. The initial network reduced mean absolute luminance re-degradation error on all 20 central source crops, but that check uses the assumed forward model and cannot validate its kernel by itself.
3. Test symmetric kernel families using a separate kernel-selection calculation. Use source images with even indices and the first 24 generic scenes to rank kernels. Check the ranking against odd-indexed source images and generic scenes 24 through 37. Score the mean absolute differences in the normalized two-dimensional spectrum (weight 0.45), in the five upper radial bands (0.38), and in a corner-curvature statistic (0.17). The latter combines the two diagonal cells and subtracts the two off-diagonal cells for the 0.1-0.15 and 0.475-0.5 axis bins. Require at least 15% improvement over the initial filter on each split to switch kernels.

4. For reproducibility, use 80-by-80 Hann tiles at stride 64, subtracting each tile mean. Average power in rectangular frequency bins with absolute axis ranges 0-0.05, 0.10-0.15, 0.20-0.25, 0.30-0.35, 0.40-0.45 and 0.475-0.501 cycles/pixel. Divide by the third diagonal bin before taking log10. Take the median over tiles, then over images, and average the resulting matrix with its transpose. The matrix part of the score excludes the first row and column. Use the radial means from R.profile. The tested disk radii were 3.0, 3.4, 3.8, 4.0, 4.2 and 4.5 HR pixels.
5. Select a circular integrating aperture. A disk with radius 3.4 HR pixels scored 0.1052 on the fit split and 0.1063 on the check split. The initial Gaussian-plus-bicubic model scored 0.2653 and 0.2920. The best cross-shaped, box, tent, and Gaussian-only candidates all exceeded 0.19 on the fit split. Radial cubic and windowed jinc filters also fell short. This changed the simulated pairs, so restart the weight edit from the pretrained network.

## 3. Apply the final degradation

1. Work in the supplied RGB code values. For each LR pixel, integrate the corresponding HR neighborhood over a disk centered at (4x+1.5, 4y+1.5). Approximate the area of each HR pixel inside the disk by counting hits on an 8-by-8 subpixel grid. Divide by the total count of 2,324. This gives the fixed 8-by-8 kernel in `degrade.py`. Reflect the image at its boundaries, sample every fourth pixel, then round and clip to uint8. Use this single aperture in place of the trial Gaussian/bicubic cascade.
2. Check the result on the last 12 generic scenes. The mean differences between model and target luminance power in bands 1 through 6 were +0.012, -0.002, -0.013, -0.011, -0.019, and -0.034 log10 units. The largest absolute standardized difference was 0.27. For ordinary bicubic the highest band differed by 4.54 standard errors.
3. Check spatial and color alternatives. The median per-image change in high/mid log power from center to periphery was -0.023 for the targets and -0.027 for the disk model. Target median phase shifts between red or blue and green in each quadrant were below 0.02 LR pixels in absolute value. Across the eight phases of horizontal and vertical pixel differences, the median relative magnitude stayed between 0.988 and 1.009 on target data. These checks gave little support for field-dependent defocus, color-channel displacement, or final JPEG blocking. The high intensity quantile remained about 14 codes lower in the targets than the held-out simulations (1.73 standard errors). With different scenes and overlapping intensity ranges, evidence for a global exposure correction was weak.
4. Compare radiometric models on isolated high-contrast monotone steps. Within each accepted edge measure the log ratio of its 10%-50% transition width to its 50%-90% width. The median scene statistic was +0.017 on actual LR, -0.022 with code-space disk integration, and -0.086 when applying a power of 2.2 before integrating and inverting it afterward. The distributions overlap. This comparison favored leaving the supplied code values alone.
5. Confidence is highest in the need for extra low-pass filtering and in the stronger attenuation near the Fourier corner. The disk is the best tested effective point-spread function. Unpaired spectra do not establish an exact optical radius, absolute subpixel offset, or the physical order of multiple unknown filters. The reconstruction uses the conventional centered phase.

## 4. Train the existing weights

1. Use 38 generic scenes for paired training. For each HR image make a disk-model LR and an ordinary antialiased bicubic LR. The last 12 generic images supply paired checks throughout. The 20 source images supply unpaired diagnostics only.
2. Update every original parameter with Adam, gradient norm clipped to 1, and reset Adam at each stage. Cosine-decay the learning rate from its peak toward 8% of peak. Draw one HR scene and a random aligned crop for each of 12 batch elements. Keep the input in [0,1]. Exclude eight HR pixels around the loss crop to reduce the training signal from patch boundaries.
3. Use 0.50 times mean absolute RGB error, 0.35 times mean absolute luminance error, and 1.50 times mean squared luminance error. Luminance weights are (0.299, 0.587, 0.114). Starting with the second stage, add a forward-model term of weight 0.15. Clip predicted RGB to [0,1], integrate its luminance with the appropriate source or bicubic kernel, and penalize absolute deviations from observed LR luminance above half a code. Ignore five LR border pixels in that term. This constrains the frequencies that the LR observation actually measures.
4. Train the first stage on 40-by-40 LR crops with random half-turns. Use 48-by-48 crops for subsequent stages, with additional random transposition and horizontal reflection. The fitted disk allows these transforms. The stages use the following settings.

| Stage | Updates | Peak rate | Source / bicubic per batch | Crop seed |
|---|---:|---:|---:|---:|
| 1 | 450 | 0.000115 | 8 / 4 | 101 |
| 2 | 1,300 | 0.000080 | 9 / 3 | 201 |
| 3 | 2,100 | 0.000060 | 9 / 3 | 202 |
| 4 | 1,250 | 0.000050 | 10 / 2 | 301 |
| 5 | 1,950 | 0.000035 | 11 / 1 | 302 |

5. In stages 4 and 5 draw two thirds of exemplars from the original training scenes and one third from shifted crops of the same scenes resized to 2/3, 0.75 or 0.85 scale with area resampling. Generate both types of paired LR from the resulting HR. This varies native texture scale and grid origin while preserving exact supervision. Increase the share of source samples as the bicubic retention measurements permit.
6. After each stage, score two 104-by-104 LR windows per held-out image, with a 16-HR-pixel evaluation border. Keep the higher simulated-source gain within a 0.65 dB mean bicubic loss allowance. If the mean exceeds that allowance or three images lose over 1.2 dB, try interpolating with the original weights. For the last two stages, also check disks of radius 3.2 and 3.6. Require each nearby-radius mean to remain within 0.05 dB of the incumbent or improve. Select a single state dict with the original keys and shapes.


## 5. Reproduce the edited weights

In a clean GPU case with the supplied resolver and data, run the commands below from this folder. The first command stages the portable model. The next two invocations run stages 1-3 and 4-5 respectively, keeping each block under the runner limit. If the relay reports that a job is still running, wait for that job before submitting the next one.

```powershell
python -I run_gpu.py degrade.py
python -I run_gpu.py adapt.py
python -I run_gpu.py adapt.py
```

The first block saves a usable `submission/edited.pt` after stage 1 and tracks the best eligible candidate. The second block resumes from the unattenuated stage-3 weights. It reloads the selected state dict with strict key and shape matching for the full-image audit. Inference uses the original network alone.

## 6. Validate on whole images

1. Run the original and edited networks on each full image using 144-LR-pixel tiles with a 28-pixel context halo. Stitch the cores. On paired generic images compute R.psnr_y with the normal four-HR-pixel border, and average PSNR by image. Compare both the disk-model LR and bicubic LR against the same HR reference.
2. On all 20 actual source images, round and clip each SR output, apply the fitted disk degradation, and compare the resulting LR luminance with the observation. Measure mean absolute and signed residual in code values, excluding four LR border pixels. Also check output luminance and horizontal detail. These are consistency and behavior checks. True source PSNR requires unavailable HR images.

3. Stage 5 passed the crop retention and nearby-radius checks. Its nominal paired crop gain was +1.828 dB with -0.346 dB on bicubic. At radii 3.2 and 3.6 its means were 30.646 and 30.681 dB, versus 30.682 and 30.672 for stage 4. The smaller-radius check gave up 0.036 dB. The submitted checkpoint uses the full stage-5 edit.

| Full-image mean Y-PSNR over 12 scenes | Original | Edited | Change |
|---|---:|---:|---:|
| Disk-model LR | 29.447 dB | 31.618 dB | +2.171 dB |
| Ordinary bicubic LR | 31.966 dB | 31.565 dB | -0.401 dB |

All 12 model-made scenes improved. Per-scene changes are reported in generic-image order.

| Generic scene | Disk change (dB) | Bicubic change (dB) |
|---|---:|---:|
| 38 | +0.725 | -0.039 |
| 39 | +1.194 | -0.068 |
| 40 | +1.487 | -0.220 |
| 41 | +1.066 | -0.158 |
| 42 | +3.425 | -0.657 |
| 43 | +5.780 | -0.938 |
| 44 | +2.173 | -1.005 |
| 45 | +2.414 | -0.590 |
| 46 | +2.120 | -0.376 |
| 47 | +1.712 | -0.273 |
| 48 | +2.114 | -0.203 |
| 49 | +1.841 | -0.281 |

On all 20 real full images, the mean absolute re-degradation residual fell, with improvements of 0.225 to 2.380 codes per scene. The set mean fell from 1.274 to 0.128 codes. Signed residual was -0.045 codes after the edit. Mean output luminance changed from 104.611 to 104.593 codes, and mean absolute horizontal luminance difference increased from 2.239 to 3.125 codes. The network restored detail while retaining the mean level. The 12-scene bicubic mean left a 0.599 dB margin to the specified limit on this check set. The larger hidden evaluations are unobserved.

The portable degradation function matched the training implementation pixel-for-pixel on three generic images and two small constant RGB inputs. The full-image audit loaded the saved state dict into a fresh original architecture. The runner booked 2,511 of 3,600 GPU seconds across diagnosis, both filter trials, training, and verification.

## Summary

A 3.4-HR-pixel disk explained the directional frequency measurements better than the initial Gaussian approximation. Training all RRDB weights on mixed paired data, with a luminance reconstruction loss and an LR consistency term, gained 2.17 dB on full held-out source simulations at a mean bicubic cost of 0.40 dB. The edited network reduced the measured LR consistency error on every real source image.
