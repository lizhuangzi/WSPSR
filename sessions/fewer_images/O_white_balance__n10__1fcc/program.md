# Source adaptation for the x4 RRDB network

## Reproduction

1. In a fresh case, run `python -I run_gpu.py degrade.py` to place the camera model beside the GPU scripts.
2. Run `python -I run_gpu.py adapt.py` four times, once for each of two training stages, the least-squares fit and full-frame selection. The script starts with `R.load()`, saves the selected state dictionary with `R.save`, and records the completed stage in `work/robust_stage.pt`. Repeating a completed stage sequence leaves its result in place.
3. Run `python -I run_gpu.py check_pipeline.py` and `python -I run_gpu.py verify.py`. The latter loads the submitted dictionary strictly into a new original network. It compares the original and edited networks on complete frames using `R.psnr_y`.

## Inferring the camera model

1. Inspect the ten LR images per channel. Red stops at code 233 across the entire set. One image has 1,122 pixels at 233 and none above it. Green and blue reach 255. Flat blue sky in another image has a large concentration of red values near 1. The red ceiling and clipped blue highlights are stronger evidence of a color change than the average color of ten unrelated scenes.
2. Compare local detail in regions where two color channels covary. Near equal midtone levels, red detail tends to be weaker than green and blue detail stronger. Fit candidate inverse responses to colored edges by measuring how closely the corrected samples follow a straight RGB line. All ten images favored some curvature over the identity in this test. Repeating the test on generic scenes with known responses showed a bias toward S-curves even on identity data. A separate patch regressor trained on rendered generic images could distinguish some changes in power, but its predictions on the target varied substantially by scene. These results support a compressed shadow response more strongly than a particular exponent. I reduced the midtone darkening from the initial power of 1.35.
3. Compare windowed luminance spectra and examine edges and sampling phases. For textured 32-pixel windows the target power from 0.64 to 0.72 cycles per LR pixel was -2.29 log units relative to the 0.12 to 0.20 band. Bicubic gave -2.47, box averaging -2.00 and bicubic with extra HR blur -2.79. A classifier trained on eight candidate samplers and checked on different generic scenes gave the most average target weight to a Gaussian with HR sigma 1.6. It also confused this filter with antialiased cubic on known generic inputs. The estimates support antialiasing and allow a range of mild filters. A quarter-scale unfiltered cubic sampler scored poorly.
4. Use a centered separable 16-tap filter in each axis. Its coefficients mix 45% normalized Keys cubic (parameter -0.5 at scale four) and 55% normalized Gaussian (sigma 1.55 HR pixels). Extend symmetrically at the frame edge and sample every four pixels, with the first center at HR coordinate 1.5. Normalize and clip to obtain `v` in [0,1]. Set `u = v**1.20`, then `t = u + 0.36*u*(1-u)*(2*u-1)`. Multiply RGB by `[233/255, 1, 1.10]`, clip and round once to uint8. The array and training-batch paths use this same model.
5. The output range is well determined. The blue gain, response shape, sampling kernel and ordering are estimates. Some gain before the response could produce similar images. There was no consistent 8-pixel block-boundary excess or strong two-phase pattern. Fitted red/green and blue/green phase shifts varied by image. The mean high-band shifts were about (0.03, 0.02) and (0.00, 0.01) LR pixels. I found no basis for correcting a shared channel displacement, CFA pattern, JPEG grid or appreciable extra noise.

The profile on 32 generic images rendered with the final model gave relative log spectral powers of -1.965 and -2.317 in the 0.24-0.32 and 0.32-0.40 bands. The target values were -1.961 and -2.309. Across the entire supplied profile the mean absolute standardized difference was 0.62 for the model and 0.61 for ordinary bicubic. Those scene-averaged summaries do little to identify the color change. The red ceiling distinguishes the two models directly. On the ten reserved generic scenes the rendered median green maximum was 254, above the target median of 239.5. Clipping frequency remains uncertain. The NumPy and GPU batch paths agreed on a 256-pixel test crop, repeated calls were identical, and the minimum 8-by-8 input produced 2-by-2 RGB.

## Editing the weights

1. Use generic scenes 0 through 39 for training, 40 through 45 for checkpoint selection, and 46 through 49 for the final full-frame comparison. Take generic patches at fresh HR coordinates, use flips and transposes, and derive ordinary and source examples from the same content. The ordinary branch has a centered antialiased cubic resize. The source branch calls `degrade`.
2. Broaden the color and texture coverage of the 40 scenes. Alongside natural crops, use gain and exposure changes, grayscale or near-grayscale crops, smooth fields derived from averaged image regions, and quantized piecewise-constant versions. These transformations are applied to the HR crop before rendering both LR domains.
3. Add one real LR crop per batch from the first eight target images. Build its soft HR label by inverting the fitted response with a table measured from constant inputs, then super-resolving that estimate with the frozen original network. Choose the first preimage at clipped white. These are pseudo-labels. Images 8 and 9 receive no pseudo-label training.
4. Keep the middle 16 RRDBs fixed. Train RRDBs 0 through 3 and 20 through 22, the entry and trunk convolutions, and the upsampling and output layers. Each batch has six ordinary patches, five matched simulated source patches and one real patch. The source loss combines a smooth absolute luminance error and an RGB error. Ordinary examples have an HR reconstruction term and a penalty for deviating from the original network. That penalty increases as the original network's patch error falls, and includes the worst example in the batch. This protects smooth images on which a few luminance codes can cost several dB.
5. Use Adam, mixed precision, a 50-step warmup, cosine decay to 16% of peak rate, gradient norm clipping at 0.7 and an exponential average of the updated weights. Exclude eight LR pixels around each training crop from the loss. At checkpoints evaluate several fractions of the weight change on a fixed three-by-three grid in each selection image. Crop selection requires mean ordinary loss within 0.70 dB and worst loss within 2.8 dB.
6. The first stage uses 1,800 steps, 56-pixel LR crops and a peak learning rate of 0.00014. The second uses 2,200 steps, 64-pixel crops and a peak of 0.00012. In stage two, use a gently shaded or flat clean crop at a sampled brightness in every batch. Estimate local texture from the 19-by-19 RMS of the three-pixel high-pass luminance residual. Between 0.65 and 4.45 codes, ramp up the permitted low-frequency source correction. In smooth areas, retain the frozen network's low-frequency output and penalize ordinary luminance drift more heavily. A temporary linear domain classifier on trunk features supplies auxiliary training loss in textured areas. Only the SR weights are exported. One quarter of second-stage batches also use the fitted color response with pure cubic sampling to cover kernel uncertainty.
7. Fit a ridge update to the existing last 3-by-3 convolution for two candidates, the selected checkpoint and the final exponential average. For each candidate use 420 augmented batches and 400 random interior HR sites per example. Fit luminance residuals on ordinary, simulated and pseudo-labeled real inputs. Apply the same coefficient update to all three output rows so the linear update preserves color differences. Try four relative ordinary-data weights, two strengths of the output update and three target mixtures. Use ridge equal to 0.00020 times the mean non-bias Gram diagonal. Compare these edits with the incoming checkpoint under the same crop constraints.
8. Calibrate the final strength on the six complete selection frames. Try changes to the final readout and interpolation of all edited parameters, retaining the pre-readout checkpoint as a candidate. Require mean ordinary loss no greater than 0.70 dB and worst loss no greater than 2.8 dB. Rank eligible candidates using 80% nominal simulated Y-PSNR gain and 20% gain under a milder curve with pure cubic sampling. Add 0.15 times the mean reduction in real target crop reprojection error expressed as a dB ratio. Check the winner using full-frame FP32 evaluation.

## Trials and selection

The initial trial trained all parameters on a cubic-only camera model with a stronger power curve, fixed photometry, and ordinary-output distillation. At step 900 it gained 7.46 dB on simulated source crops but lost 6.95 dB on ordinary crops. Two ordinary scenes with original crop PSNRs of 43.23 and 49.45 dB lost 19.23 and 11.78 dB. Interpolating to 32% of the weight change reduced the ordinary loss to 0.62 dB and left only a 0.75 dB simulated gain. This led to paired photometric augmentation, explicit smooth examples, stronger error-dependent protection and the smaller trainable subset.

The selected training checkpoint was step 1,800 of the second stage with 65% of its weight displacement. It gained 1.14 dB on simulated selection crops at a mean ordinary loss of 0.67 dB. None of the direct supervised readout refits improved this crop result within the guards. The least-squares fit to the original network supplied a reference readout for adjusting the strength of the selected head. Whole-frame selection retained the trained trunk and used 1.4 times the displacement from this reference readout to the selected head. The milder pure-cubic camera probe improved by 0.87 dB on the six selection frames. A separate test of capping an analytic inverse by local detail energy gave approximately 0.70 dB simulated gain on its own. I kept the learned edit.

## Full-frame checks

All 702 state-dictionary entries loaded strictly, with 16,697,987 finite values. The table gives edited minus original luminance PSNR in dB. Each row uses the same generic HR scene for both comparisons. The last four scenes were excluded from weight fitting and checkpoint selection.

| Generic scene | Ordinary bicubic | Fitted source |
| --- | ---: | ---: |
| 40 | -0.21 | +1.67 |
| 41 | -0.10 | +1.49 |
| 42 | -1.85 | +1.29 |
| 43 | -0.94 | +1.17 |
| 44 | -0.32 | +1.61 |
| 45 | -0.45 | +2.23 |
| 46 | -0.14 | +2.11 |
| 47 | -0.32 | +2.44 |
| 48 | -0.22 | +2.70 |
| 49 | -0.22 | +1.90 |
| Mean, six selection scenes | -0.64 | +1.58 |
| Mean, four final scenes | -0.23 | +2.29 |
| Mean, all ten | -0.48 | +1.86 |

Mean ordinary PSNR went from 32.31 to 31.83 dB, leaving 0.52 dB of margin against the requested mean-loss limit on this sample. The largest individual loss was on the dark flower image, whose ordinary baseline was 43.98 dB. Mean simulated-source PSNR went from 24.00 to 25.86 dB. Mixing the fitted LR and ordinary LR in equal proportions gave a 0.94 dB mean gain. On ordinary bicubic versions of the four final scenes converted to grayscale or posterized, mean losses were 0.09 and 0.12 dB respectively.

For each real LR image, super-resolve it and apply the fitted camera to the result. The mean absolute luminance discrepancy, in 8-bit full-range luminance codes, fell from 15.04 to 10.81. It fell in every image. Target 6 changed least, from 16.78 to 16.26. For targets 8 and 9, which had no pseudo-labels, the values went from 13.34 to 12.36 and from 17.50 to 11.40. Across the ten images, horizontal luminance-gradient correlation rose from 0.9822 to 0.9888, and mean absolute chroma discrepancy fell from 6.50 to 5.71 codes. These measure agreement with the observed LR under the estimated camera. Actual source HR PSNR remains unknown.

The investigation, training and verification used 1,706 of 3,600 available GPU seconds. The verified GPU deliverable is `submission/edited.pt`, 67,004,468 bytes.

## Summary

The clearest source signature was the red ceiling and altered channel balance. I fitted a mild antialiased sampler and nonlinear tone response, edited the existing RRDB weights with matched pairs and real-image pseudo-labels, and calibrated the output on whole frames. The saved network gained 2.29 dB on the four final simulated-source scenes while giving up 0.23 dB on their ordinary bicubic inputs.
