# Source adaptation of the x4 RRDB

1. **Diagnose the source.** Inspect a montage of all 20 native images and compare their statistics with the first 30 generic images after ordinary `R.bicubic` downscaling. The source includes skies, foliage, stonework, clothing and fur. Fine edges appear mainly in luminance. Red–green fine-detail correlation averaged 0.990 on source images and 0.923 on generic inputs. Log high-band chroma/luminance power averaged −2.30 and −1.15, respectively. Luminance differences by radial frequency band were smaller, all within two estimated standard errors. At horizontal eight-pixel boundaries the mean source luminance jump was 1.35 times the all-phase average. The generic value was 1.00. At the highest diagonal frequency of aligned 8×8 cosine-transform blocks, 97% of source coefficients had magnitude below 0.8, versus 51% on generic images, in 8-bit luminance units. The evidence for block compression and loss of fine colour detail is strong. Different scenes and broad per-image brightness ranges make any source-wide tone correction uncertain. I kept the measured large-scale tones.

2. **Split the data before fitting.** Use generic images 0–29 for the clean-patch distributions and paired SR training. Use center crops of 30–39 to select a checkpoint. Reserve 40–49 for a full-image bicubic check. Keep source images t04, t09, t14 and t19 out of all RRDB weight updates. Use those four for source-side validation and include all 20 in the final audit.

3. **Make a first restoration and save an early edit.** Fit a 72-component zero-mean Gaussian mixture to the 35 non-DC coefficients of ordinary 6×6 luminance patches. Draw up to 7,200 patches per training image, rotate samples and run 38 minibatch covariance updates. On each actual source image, estimate every overlapping patch from its two most likely clean components. Average overlaps, then constrain the change to that image's observed 8×8 coefficients. For each AC frequency, use half the lower quartile of the populated magnitudes above 3.5 as its local tolerance, with the bounds and sparse-sample fallback in `observations`. Limit the DC change to eight coefficient units, equivalent to one mean pixel level. Take six passes with decreasing regularization scales from 6 to 1.35. This uses clean and observed patch statistics directly. The only generic HR→LR operation is `R.bicubic`.

   Fit an update to the original final 3×3 convolution and its bias by ridge regression. Use one 48×48 LR crop per training image. The desired outputs are generic HR crops and the original RRDB's x4 outputs on the restored source crops. Zero the residual within 16 output pixels of the crop border. Use a ridge factor of 0.00015 and apply 80% of the fitted update. Save this first usable state with `R.save`.

4. **Test what the first restoration misses.** Withhold one of eleven low/mid-band native AC coefficients in one quarter of the blocks on each of the four source validation images. Set these entries to zero initially and exclude them from the fidelity updates. Compare estimates with the original withheld measurements. This measures prediction of available source information. It cannot measure reconstruction error against source HR. The mixture underestimated directional detail. An initial 800-step RRDB fine-tune learned the mixture references and lost about 0.16 dB on ten reserved bicubic images, but improving the references offered a way to recover more structure.

5. **Learn clean coefficient conditionals.** On the same 30 ordinary bicubic images, take intact 8×8 blocks at different origins and orientations. Fit a three-degree-of-freedom Student distribution for each coefficient. Its predictors are the eight surrounding blocks and the other groups of coefficients at the center. Eight separate output heads each exclude their own group of eight coefficients from their center inputs. Train for 11,500 AdamW updates with batches of 1,024, peak learning rate 0.0012 and cosine decay. The loss combines conditional negative log likelihood and a small normalized smooth-L1 term. This temporary estimator learns from clean images alone.

   On each actual target, use seven damped updates toward the conditional mean within its own observed coefficient bounds. An aligned-only version predicted withheld measurements better, but left a statistical grid bias. In the 4,300-update pilot, the full-image mean boundary/interior ratio was 1.142 for the aligned estimate and 1.119 for the mixture. Add ten passes with translated block origins to join evidence across those boundaries. This lowered the pilot ratio to 1.062 and improved the withheld-coefficient error on all four images. It also reduced the strongest one-pixel gradients more than the mixture did. Blend 20% mixture, 20% aligned and 60% translated estimates to preserve more edge contrast. With the longer fit, the blend retained 92–99% of the five-pixel contrast on the strongest 5% of such horizontal differences in each source image.

6. **Restore supported colour detail.** Estimate the local chroma–luminance slope from low-pass fields in 9×9 neighborhoods of each real source image. Use squared local correlation to weight the missing fine chroma predicted from the restored luminance. Cap the update and remove its luminance component before clipping. This transfers detail at edges where the colour and brightness evidence agree. Feed the result through the frozen original SR model in four rotated/reflected views, undo the transforms and average. These x4 references are training labels for the 16 real source inputs.

7. **Edit the whole RRDB.** Starting from the ridge checkpoint, train all original parameters for up to 1,800 Adam steps. Each batch has six native source crops with their restoration labels and four ordinary bicubic crops with their genuine HR labels. Draw 48×48 LR crops with random flips and transposition. Exclude the outer 16 output pixels from the losses. Use RGB Charbonnier error plus squared luminance error, a generic-loss weight of 0.6, gradient-norm clipping at 0.5 and a cosine learning-rate decay from 0.000035 to 15% of that value. At 450, 900 and 1,800 updates, retain the checkpoint with the lowest withheld-source native-scale reference RMSE, subject to a generic mean crop loss below 0.50 dB and every generic crop loss below 1.15 dB. The final state contains only the original RRDB parameter keys and shapes.

8. **Reproduce and verify.** From the case directory run `python -I run_gpu.py adapt.py` in the foreground. If the relay's 11-minute wait expires, run `python -I run_gpu.py --wait`. The script starts from `R.load()`, writes `submission/edited.pt`, reloads it strictly and checks the tensors are finite. It measures both networks by full-frame forward passes on all 20 native images and all 20 held-out generic images. For generic inputs it uses `R.psnr_y` against genuine HR, with the standard four-pixel border. For source inputs it reduces the x4 outputs to the native scale with the same fixed antialiased bicubic operation for both networks. The source checks measure grid discontinuity, agreement with the restoration reference, coarse tone drift and strong-edge contrast.

## Measured results

The table gives RMS error in orthonormal DCT coefficient units on the withheld native measurements. All four validation images improved at each refinement.

| Image | Zero initialization | Clean mixture | Learned aligned estimate | Translated refinement |
|---|---:|---:|---:|---:|
| t04 | 44.43 | 39.96 | 21.82 | 20.75 |
| t09 | 67.37 | 63.05 | 41.22 | 39.63 |
| t14 | 46.43 | 40.14 | 22.06 | 20.38 |
| t19 | 52.25 | 47.04 | 31.68 | 30.19 |

The early readout edit reduced the center-crop grid ratio from 1.303 to 1.282. Its worst bicubic crop loss was 0.116 dB. This small effect motivated training the trunk as well as the readout. The chroma-guided labels increased the native fine-chroma/fine-luminance RMS ratio from 0.094 to 0.120.

The 900-step checkpoint had the lowest native reference RMSE on the four validation crops. It was 1.850 levels, compared with 1.908 at step 450 and 1.855 at step 1,800. I kept step 900.

| Full-image source check, mean over 20 | Original RRDB | Edited RRDB |
|---|---:|---:|
| Mean absolute gradient at block boundaries divided by mean inside blocks | 1.360 | 1.064 |
| Native luminance RMSE versus restoration reference, 8-bit levels | 3.271 | 1.521 |
| RMS change in 16×16 mean luminance versus the input, 8-bit levels | 0.161 | 0.109 |
| Contrast gain on the strongest 5% of one-pixel horizontal differences | 0.999 | 0.844 |
| Contrast gain on the strongest 5% of five-pixel horizontal differences | 1.003 | 0.962 |
| Fine-chroma/fine-luminance RMS ratio | 0.090 | 0.097 |

All 20 boundary ratios decreased. The edited ratios ranged from 1.011 to 1.153. The one-pixel contrast loss quantifies the smoothing tradeoff. Five-pixel contrast and coarse brightness were substantially better preserved. The luminance reference is inferred from the observations. True source HR PSNR remains unknown.

| Full-image ordinary bicubic check | Original mean PSNR-Y | Edited mean PSNR-Y | Mean change |
|---|---:|---:|---:|
| Images 30–39, used for crop selection | 30.978 dB | 30.896 dB | −0.082 dB |
| Images 40–49, reserved for full-frame checks | 32.312 dB | 32.140 dB | −0.172 dB |
| All 20 images held out of weight fitting | 31.645 dB | 31.518 dB | −0.127 dB |

Individual full-image changes in dB, in index order follow.

- **30–39** — −0.014, −0.096, −0.305, −0.018, −0.030, −0.092, −0.052, −0.068, −0.026, −0.114.
- **40–49** — −0.019, −0.043, −0.217, −0.360, −0.487, −0.314, −0.092, −0.148, +0.044, −0.087.

The worst observed drop was 0.487 dB on image 44. The 20-image mean leaves 0.873 dB of margin to the 1.0 dB limit on this check. The larger evaluation set was unavailable.

**Summary.** The dominant source signature was eight-pixel blocking with weak fine chroma. Training the RRDB on restorations of actual source inputs reduced the excess boundary gradient on every source image while preserving coarse tone. The saved 67,004,212-byte state dict strictly reloaded with all 702 tensors and 16,697,987 values. The runner booked 1,228 GPU seconds in total, including diagnostics, trials, the final run and verification.
