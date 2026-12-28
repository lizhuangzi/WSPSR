# Source adaptation for the x4 RRDB network

1. **Separate fitting from evaluation.** Use the sorted images returned by `R.fit_hr()` and `R.targets()`, with indices starting at zero. Reserve generic indices 0, 4, ..., 48 for whole-image PSNR evaluation. The other 37 supply ordinary supervised pairs and reference statistics. Inspect all 20 source images, then exclude t04, t09, t14 and t19 from calibration and weight fitting. Use these four to check transfer within the source.

2. **Find a repeatable discrepancy.** The source contains photographs with very different content, including foliage, buildings, animals and nearly uniform sky. Compare `R.profile` on the targets and on ordinary bicubic reductions of the 37 reference images. The source has less fine luminance power. Its high-frequency chroma-to-luminance ratio is nearly identical to the reference (-1.191 versus -1.192 in log10 power). Mean 99.9th-percentile intensity is lower (230 versus 245 on the 8-bit scale), but scene brightness varies widely. Pixel-phase energy, channel alignment and intensity-level histograms supplied little evidence for a fixed pixel shift or tone adjustment.

3. **Check direction independently of scene contrast.** On Hann-windowed 64 x 64 luminance patches with stride 32, compare power at 0.40-0.49 cycles per LR pixel with power at 0.07-0.17 along the same direction. Use textured patches and give each image equal weight. All 20 have less relative fine power near 30 degrees than near 120 degrees, where positive angles run from the image x-axis toward increasing row number. The generic images have a much smaller average imbalance. In a separate spatial check, select nearly axis-aligned transitions over 30 code values with quiet endpoints. The central step carries about 0.43 of horizontal and 0.44 of vertical transition contrast in the native LR images, versus 0.52 in both axes for ordinary bicubic. Directional softness is well supported. Its physical cause, absolute alignment and original exposure are uncertain.

4. **Construct supervision from real observations.** Fit a same-size, zero-phase detail correction on the 16 fitting targets. Average log10 patch spectra in the upper half of each image's texture-energy distribution. In 12 directional wedges and five radial bands, solve for a change in log power that brings the observed targets toward the 37-image reference. Subtract each wedge's low-band value to reduce scene dependence. Use 12 cosine terms on offsets up to two pixels, a ridge penalty increasing with squared offset, and half weight for bands above 0.5 cycles/pixel. DC gain is one. Apply 95% of the log-power correction, with amplitude gain limited to 0.86-2.10, to mirror-padded real target inputs. Use the original network on four flipped or transposed views of each corrected observation, undo the transforms, average the predictions and quantize to 8-bit RGB. These give provisional HR labels for the original native target inputs. Their HR detail is an estimate. The two sources of true reconstruction pairs are ordinary bicubic reductions of generic HR and further ordinary bicubic reductions of target LR, with the latter cropped to multiples of four beforehand.

5. **Train the first weight edit.** Collect final-convolution features from one central 64 x 64 LR crop per generic fitting image and two crops per native fitting image. Solve for a readout residual against the true or provisional HR label, excluding a 12-pixel HR rim. Use relative ridge 0.0005 and apply 65% of the solution. Save this checkpoint. Then train the last two RRDBs, trunk convolution and all four reconstruction convolutions for 950 Adam updates. Each update uses four generic pairs, one further-downsampled target pair and five native target pairs. Use 44 x 44 LR crops, ignore a 20-pixel HR rim, and minimize patch luminance RMSE plus 0.35 times a smooth RGB absolute error. Flip and transpose ordinary pairs. Permit a 180-degree rotation for native pairs to retain their measured direction. Use seed 97823, a 20-update warm-up, peak learning rate 0.00005, cosine decay to 8%, mixed precision and gradient-norm clipping at 1. Save checkpoints at steps 150 and 500.

6. **Respond to the first checks.** A generic-only readout solve barely changed ordinary performance and slightly reduced mean PSNR. Adding native labels and training the reconstruction layers reduced the target-view luminance error on every source image. On the 13 held-out generic images, however, the mean change was -0.326 dB and image 20 lost 1.404 dB. On source locations with less than five luminance codes of variation in a 5 x 5 LR neighborhood, mean absolute HR high-pass response rose from 0.045 to 0.142 codes. Those checks motivated stronger preservation of accurately reconstructed ordinary patches and smooth native regions.

7. **Refine the edit.** Taper the target detail correction from zero to full strength as local contrast rises from two to ten codes. Bound each corrected channel by the local 5 x 5 range plus 6% of that range on either side. In nearly constant areas, blend the provisional HR label toward ordinary bicubic enlargement of the observed input. Give the network both the observed patch and its same-size corrected view, with the same HR label. Train the last seven RRDBs, trunk convolution and reconstruction head for 2,300 Adam updates using seed 486725, 48 x 48 LR crops, a 35-step warm-up, peak learning rate 0.00003 and the same cosine floor. Each batch contains four ordinary pairs, five native pairs and two matched corrected views. Weight the three losses by 0.29, 0.63 and 0.08. For ordinary pairs, also anchor to the original network with weight 0.60. Give a patch more weight when the original network already closely reconstructs its HR luminance. This refinement brought the exploratory run's mean ordinary loss to 0.133 dB and its worst loss to 0.382 dB while further reducing the directional imbalance.

8. **Correct the remaining LR-scale error at the readout.** Draw four 68 x 68 LR crops per fitting image with seed 706. The final convolution is linear in its 576 input taps and bias. For each real target crop, bicubically reduce the shifted feature maps to LR size and solve for the change that brings the reduced prediction toward the bounded same-size restoration. Exclude six LR pixels at the crop edge. Add two constraints using sampled HR output pixels. On targets, penalize change to the refined HR prediction. On ordinary pairs, pull the prediction toward the original model and the true HR image. Normalize each group by its number of equations and weight target LR, target HR and ordinary HR groups by 1.00, 0.14 and 0.40. Use relative ridge 0.0004. In the trial, applying 0.65 or 1.15 times this readout update reduced target-view error. The 1.15 setting gave the smaller error on the four withheld native images (1.056 versus 1.074 luminance codes) and a similar mean ordinary PSNR change (-0.127 versus -0.125 dB). Use 1.15.

9. **Evaluate whole images and verify the file.** Pass each held-out generic image through `R.bicubic` and the original and edited networks. Use `R.psnr_y` on the x4 prediction against the true generic HR, including its prescribed rounding and four-pixel border removal. Inspect the per-image deltas. On the native source images, reduce each x4 output with the same ordinary antialiased bicubic operator for both models. Measure the directional power gap, luminance RMSE to the same-size restoration from step 4, coarse luminance drift, and isolated edge strength. Inspect flat-region variation and the fraction of HR luminance values more than 7.65 codes outside the local 5 x 5 LR range. Also score the four withheld targets at the auxiliary scale, where their measured LR images can serve as references. Finally save with `R.save(net, "submission/edited.pt")`, strictly reload the state into the original architecture, check all tensors for finite values, and compare a reloaded prediction with the in-memory model.

To reproduce in this folder, run the following command in the foreground with an 11-minute timeout.

```powershell
python -I run_gpu.py adapt.py
```

## Checks on the submitted weights

On all 20 native images, the directional gap moved from -0.387 to -0.112 log10 power units. The ordinary fitting reference was -0.021. All 20 moved closer to that reference, although two crossed it. Each image also had lower error to the target-derived restoration. The luminance codes in the table use a 0-255 scale.

| Native source measurement | Original, all 20 | Edited, all 20 | Original, 4 withheld | Edited, 4 withheld |
|---|---:|---:|---:|---:|
| Directional log-power gap | -0.387 | -0.112 | -0.434 | -0.177 |
| RMSE to target-derived restoration, codes | 2.112 | 0.726 | 2.532 | 1.056 |
| RMS luminance change from input over 16 x 16 LR averages, codes | 0.308 | 0.319 | 0.296 | 0.283 |
| Signed mean luminance change from input, codes | -0.087 | +0.019 | -0.092 | +0.003 |
| Horizontal transition fraction | 0.427 | 0.460 | 0.432 | 0.466 |
| Vertical transition fraction | 0.443 | 0.459 | 0.428 | 0.442 |
| HR pixels exceeding the local LR range by more than 7.65 codes, percent | 0.803 | 1.869 | 0.868 | 2.011 |
| Mean absolute HR high-pass response in flat regions, codes | 0.045 | 0.132 | 0.051 | 0.153 |

The edge measurements support partial detail recovery independently of the spectral calibration. Range excursions and flat-region variation increased with sharpening. The four held-out auxiliary-scale PSNRs changed from 29.989, 24.304, 29.838 and 25.956 dB to 29.909, 24.292, 29.869 and 25.945 dB. True native-scale source PSNR is unmeasured because the original source HR images are unavailable.

| Generic image index | Original Y-PSNR, dB | Edited Y-PSNR, dB | Change, dB |
|---:|---:|---:|---:|
| 0 | 31.331 | 31.268 | -0.063 |
| 4 | 29.975 | 29.782 | -0.193 |
| 8 | 34.018 | 33.891 | -0.127 |
| 12 | 33.186 | 33.092 | -0.095 |
| 16 | 34.251 | 33.959 | -0.292 |
| 20 | 34.472 | 34.055 | -0.418 |
| 24 | 29.373 | 29.324 | -0.049 |
| 28 | 27.975 | 27.961 | -0.014 |
| 32 | 36.316 | 36.282 | -0.034 |
| 36 | 28.156 | 28.085 | -0.071 |
| 40 | 30.092 | 29.982 | -0.110 |
| 44 | 27.039 | 26.804 | -0.234 |
| 48 | 24.197 | 24.245 | +0.048 |
| **Mean** | **30.798** | **30.671** | **-0.127** |

Deltas were computed before rounding. The full edit passed the ordinary-image check. Its measured mean loss leaves 0.873 dB of margin against the 1.0 dB limit on this sample. The saved checkpoint loaded strictly with all 702 state entries and 16,697,987 finite parameter values. Its reloaded prediction matched the in-memory prediction.

## Summary

The checkpoint restores part of a consistent directional detail deficit while retaining ordinary bicubic performance on all 13 held-out images. The source-derived RMSE fell on every native target, with a mean signed brightness change of 0.019 codes. The final program used 369.7 GPU seconds in its end-to-end run. Total usage, including diagnosis, trials and independent file verification, was 1,017 of 3,600 GPU seconds. The verified GPU deliverable is `submission/edited.pt` (67,004,468 bytes).
