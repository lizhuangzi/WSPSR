# Source adaptation procedure

## 1. Identify the source pipeline

1. Load the 20 RGB target images with `R.targets()`. Use the first 36 generic HR images for fitting and keep the last 14 scenes aside for checkpoint selection and testing. Crop only the bottom and right to multiples of eight when synthesizing source pairs.
2. Measure the spatial upper envelope of the maximum RGB channel. For each pixel, compute squared distance from the frame center divided by the squared half-diagonal. Call this value `r2`. Pool the brightest observed samples in narrow bins of `r2`, and check the curve within individual scenes. Using physical pixel distances gave a tighter envelope than normalizing the two axes independently. A robust fit to nearly flat highlights in target 09 gave a center near 254.5, a falloff of 57.7 code values and an exponent of 1.092 on `r2`.
3. Use the achromatic gain `1 - 0.23 * r2**1.10`. It gives unit gain at the center and approximately 0.77 at a corner. Across all 20 targets the largest excursion above the predicted 8-bit ceiling was 0.53 code. In the 14 withheld ordinary bicubic images, 12 had pixels exceeding the ceiling by over two codes. This is the best identified part of the model.
4. Estimate the sampling filter separately from the shading. Compare tapered luminance spectra, spectra by angle and radius, and nearly axis-aligned high-contrast edges with stable plateaus on both sides. The median largest one-pixel fraction of an isolated edge transition was 0.433 on target images and 0.539 on generic bicubic. The target 95th percentile was 0.742 versus 0.860. An additional 0.5-pixel Gaussian on the LR grid brought the latter to 0.711 and a 0.65-pixel Gaussian took it to 0.618. Use a modest, isotropic Gaussian of standard deviation 1.20 **HR pixels**, folded into a centered, antialiased Keys cubic x4 decimator. Mirror the endpoints, clamp the continuous sampled RGB to the 8-bit range, multiply by the field and round once. These operations and their boundary convention are implemented in `degrade.py`.
5. Compare target, synthetic and ordinary inputs with `R.profile`. Across 36 generic scenes the mean absolute standardized discrepancy was 0.83 for the model and 1.53 for bicubic. The highest-frequency luminance band was -3.587 on the targets, -3.618 under the model and -3.148 for bicubic. The level-occupancy discrepancy persisted (0.882 target, 0.943 model). Unpaired scene brightness and texture affect these measurements.
6. The effective blur is less certain than the light falloff. The data do not identify the exact optical kernel or precisely order shading and resampling. Slowly varying shading nearly commutes with a short filter. A search for excess duplicate integer levels under candidate radial gains gave no support for attenuating an already rounded LR image. Gradient energies by eight-pixel phase were within about 1% of uniform on average. The chroma spectra, two-pixel phase statistics and cross-channel registration did not justify JPEG blocking, a Bayer pattern or a color shift. Directional spectra, a search for resampling-phase oscillations, and curvature of long lines did not establish a common geometric warp. No additional noise, global tone curve or warp was fitted.

## 2. Edit the weights

1. Start from `R.load()`. Save a first usable checkpoint by multiplying the last RGB convolution's weights and bias by 1.005. A gain sweep gave +0.18 dB on simulated source pairs and -0.16 dB on ordinary pairs at this setting.
2. Reuse existing channels to convey frame position. Rank the 64 trunk channels by activation energy times outgoing squared weight. Reserve four low-ranking channels for left, right, top and bottom boundary signals and two for intermediate values. In alternating RRDBs, shift two signals through 14 one-pixel shifts along an axis. Each tap uses 0.88 of the shifted value and 0.12 of the center value. Zero padding supplies the physical boundary. Compensate explicitly for both 0.2 residual multipliers. Prefer weakly used dense features for these paths and mask gradients on their written rows. A full-frame test in FP32 with TF32 disabled matched the calculated distance signals within 0.000001.
3. Train on aligned source and ordinary pairs. Use whole frames to synthesize the shading. Crop corresponding LR and HR rectangles together. During crop training, substitute the boundary signals that the same convolutions would have produced on the full frame. Later stages cache the native full-frame responses. Score entire held-out images with these substitutions disabled. Save only the original network's state dictionary.
4. Warm up for 1,100 Adam steps at a peak rate of 0.00016 with 12 crops of 36 LR pixels. Use rotations/reflections, random field locations and ordinary bicubic replay. Match HR luminance RMS, RGB absolute error and pooled luminance. Use the original network's bicubic luminance output as an additional clean target. Weight scenes by their original reconstruction error so a small photometric shift on a smooth scene matters during training.
5. Learn a texture cue in the first RRDB. Fit a convolution on its existing dense features for 1,600 steps to separate synthetic source crops, ordinary bicubic crops and crops from target images 00-13. Fold the scalar readout into four existing convolution rows and freeze the stem and first block. Continue for 1,800 SR steps at 0.00011, using 40-pixel LR crops and 12 samples per step. For genuine LR crops, compare the pooled SR with the observed RGB divided by the fitted light field. This supplies only coarse radiometric supervision. Images 14-19 supply no training patches or domain labels.
6. Fit a linear light-level readout on the first-block features and add it with opposite signs to oppositely directed paths. Run 2,200 further steps at 0.00007, with 69% clean examples among the paired examples. Vary orientation, exposure and the placement of the scene in the frame. In transformed examples, reflect the image at its boundaries and reapply shading at the new coordinates. Relocated examples recover pre-shading radiance from the existing quantized pair, which introduces up to roughly one code of roundoff. Retain original-network clean targets. From this stage onward evaluate exponential moving averages over approximately 100 steps.
7. Use the measured peripheral brightness ceiling to identify some ordinary inputs. Decode local RGB by ridge regression in the fourth RRDB. Combine brightness with the four boundary signals. Calibrate a conservative threshold using the 36 training scenes and first 14 targets. Write the threshold, clipping and spatial propagation into ordinary convolution rows using the native leaky-ReLUs. On initial testing the propagated cue activated in 9 of the 14 ordinary validation frames and in none of the 20 target frames. Train the remaining weights for 2,350 steps at 0.000115. Mix genuine target crops with paired source and bicubic crops. Include low-detail versions of the generic photographs because the ordinary-input limit is particularly sensitive to smooth regions.
8. Restore the original upsampling decoder and fit the final LR trunk convolution to the original network's bicubic features. Accumulate separate normal equations on 11,000 sites per training image per domain. Try clean weights of 1, 4, 12 and 35 with relative ridge 0.00003. Use the best source/ordinary tradeoff as initialization. Continue for 2,000 steps at 0.00008 with 8 crops of 56 LR pixels, discarding an 8-LR-pixel rim from the loss. Add a loss on the canonical bicubic features and a penalty on clean luminance drift relative to the teacher's local reconstruction error.

9. Recalibrate the peripheral detector on 3-by-3 spatially averaged decoded colours. Require three neighbouring bright responses before propagating the cue. From the resulting checkpoint, update only the input-weight columns that read the propagated cue in later convolutions. For 1,000 steps, sample ordinary patches from its active area and match the original SR luminance. This isolates most of the ordinary-image repair to locations where the cue is present.

## 3. Checks and selection

The final check reloaded all 702 state-dictionary tensors into a fresh original architecture (16,697,987 parameters), checked finiteness, and ran full images. It also checked the degradation function's shape, dtype and repeatability on an 8-by-24 RGB crop. PSNR uses `R.psnr_y`, including output quantization and the four-HR-pixel evaluation border.

| Held-out input, 14 scenes | Original mean PSNR-Y | Edited mean PSNR-Y | Change |
|---|---:|---:|---:|
| Simulated source | 26.375 dB | 29.463 dB | +3.088 dB |
| Ordinary bicubic, original image dimensions | 32.238 dB | 31.491 dB | -0.747 dB |

| Generic index | Simulated source change (dB) | Ordinary change (dB) |
|---|---:|---:|
| 36 | +1.436 | -0.528 |
| 37 | +6.802 | -1.193 |
| 38 | +1.993 | -0.126 |
| 39 | +1.946 | -0.415 |
| 40 | +1.822 | -0.561 |
| 41 | +5.421 | -0.492 |
| 42 | +1.243 | -0.763 |
| 43 | +7.004 | -1.649 |
| 44 | +1.860 | -1.227 |
| 45 | +2.916 | -1.175 |
| 46 | +3.441 | -0.687 |
| 47 | +2.291 | -0.448 |
| 48 | +1.188 | -0.588 |
| 49 | +3.865 | -0.612 |

The ordinary mean leaves 0.253 dB of margin against the specified limit. Four scenes individually lost more than 1 dB. These scenes were used for checkpoint selection and do not determine the hidden population mean. On simulated source frames, mean signed luminance error at the rim improved from -13.47 to -4.10 code values. In the center it changed from -1.55 to +0.99.

For the real source check, degrade the quantized SR result again and compare it with the observed LR image. Average luminance residuals over 12-by-12 LR tiles before taking each image's RMS. Also compare the SR area average against observed LR divided by the fitted gain in regions where gain is below 0.91. This tests the direction and size of the exposure correction. Real HR is unavailable, so this check cannot measure true source PSNR or validate every recovered texture.

On all 20 genuine inputs, pooled reprojection RMSE fell from 8.28 to 3.49 codes. The six images excluded from weight fitting improved from 10.61 to 4.63. Mean rim bias on all 20 moved from -13.59 to -3.65 codes. The final ordinary-input cue activated on zero area in these 20 frames.

### What changed after testing

- A 600-step conventional all-weight edit gained 2.46 dB on model-made pairs and lost 1.06 dB on bicubic. A more conservative, teacher-anchored conventional checkpoint reached +1.81 / -0.74 dB. It served as an early fallback.
- Frame-aware training alone reached +3.27 / -1.60 dB. Texture-guided training reached +3.56 / -2.07 dB. Smooth ordinary scenes suffered the largest exposure errors. The peripheral brightness cue, its spatial averaging and the fit limited to cue-reading weights addressed these false corrections. For example, ordinary scene 43 fell by 7.57 dB before the final cue recalibration in the training-precision check.
- The final clean-input repair checked 200, 500 and 1,000 updates. The selected checkpoint was the first of these. An additional 1,500 decoder-only updates, eight decoder interpolations and clean-weighted final RGB readout solves did not improve the selected source gain within the screening margin. The replay program includes the stages that produced the selected edit.
- Sensitivity to the optical model remains. With shading alone and ordinary bicubic sampling, the mean gain was only 0.63 dB. In a separate stress test, a separable 5-tap binomial filter softened every HR reference before ordinary bicubic sampling. The edit lost 5.03 dB there. A further 620-step decoder fit including mildly softened ordinary photographs reduced this stress loss to 2.44 dB at its strongest setting, but reduced simulated-source gain to 2.19 dB and increased ordinary loss to 0.81 dB. No tested mixture met the joint retention and stress-test selection criteria. The submitted weights retain this sensitivity to globally softened input.

## Reproducing the run

Use a fresh case budget and the supplied `resolve.py` environment. From this folder, stage the degradation function with `python -I run_gpu.py degrade.py`, then invoke `python -I run_gpu.py adapt.py` for each phase until it prints `complete`. If a foreground call returns while its remote script is active, use `python -I run_gpu.py --wait`. The program records completed phases in `work/adapt-stage.txt` and saves intermediate weights under `work/`. The deployable checkpoint is `submission/edited.pt` in the GPU case folder. Evaluation loads it directly into a fresh `R.load()` model. The crop hooks, cached activations, comparison model and regression code are used only to produce or check the weights.

## Summary

The clearest source signature is radial light loss. Mild additional blur is supported, with uncertainty about its exact kernel. The selected native weight edit recovered 3.09 dB on simulated source inputs and lost 0.75 dB on ordinary bicubic inputs. Real-image reprojection improved, while globally softened ordinary input remains a limitation. Total GPU use, including diagnosis, unsuccessful trials and verification, was 3,563 of 3,600 seconds.
