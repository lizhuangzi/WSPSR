# Adapting the x4 network

## Estimate the forward model

1. Use the supplied LR RGB image at native resolution. It is a night photograph with bright point sources, metal struts and a large smooth blue sky. Compare its statistics against bicubic reductions of generic images 0-34. Reserve images 36-49 from fitting and training throughout. With a single target, compare the raw measurements and variation across scenes. A standard error estimated from a sample of one is undefined.
2. Look for artifacts with fairly specific signatures. Mean adjacent-pixel luminance differences at the eight column phases ranged from 5.26 to 5.74 code values, and at row phases from 5.89 to 6.16. The block-boundary phase did not stand out. Almost all 256 levels were occupied. The log phase-two fine-detail energy ranges were 0.015, 0.017 and 0.041 for RGB. These data give little support for strong final JPEG compression, bit-depth reduction or a prominent Bayer pattern. The sky and the illuminated metal explain much of the unusual color distribution. A global inverse tone curve, white balance or chroma subsampling would require stronger evidence.
3. Estimate direction before estimating blur strength. In 48-pixel textured windows, compare directional luminance power at 0.44-0.50 cycles/LR pixel with power at 0.12-0.23 along the same direction. Relative to the generic bicubic median, the target log10 ratios differed by -0.44 horizontally, -0.44 at 15 degrees, and +0.07 vertically. Independent evidence comes from the clipped red sky. Across 1,011 overlapping smooth 16-pixel tiles, plane-detrended lag-one correlations were 0.214 horizontally, 0.118 vertically, 0.090 down-right and 0.047 down-left. The asymmetry recurred in upper and lower subsets.
4. Fit subpixel edge profiles where the foreground borders the nearly black red sky. Fit a slowly varying boundary, foreground level and quadratic shading on the metal side, with Gaussian integration across the boundary. Four nearly vertical edges yielded effective normal widths of 0.569-0.598 LR pixels. The two oppositely slanted struts yielded 0.383 and 0.529 LR pixels at their lower boundaries. The latter measurement distinguishes the sign of the tilt. The widths contain both the source degradation and softness already in the photograph. A moderate, positive, tilted kernel fits these observations. For example, among red samples below 3 within one pixel (including diagonals) of a red value above 50, the counts at levels 0, 1 and 2 were 0, 77 and 237. Strong negative filter lobes at that boundary are unlikely.
5. Model weak noise before spatial averaging. The sky's red channel has a floor near one code value, with small correlated excursions. Across the smooth tiles, 1.09%, 87.38% and 11.53% of samples were at 0, 1 and 2. In the subset with tile mean below 1.02 the corresponding proportions were 3.92%, 93.07% and 3.01%. Clipping a weak centered perturbation near black before averaging gives a positive floor. The green and blue residuals are larger and correlate with each other (0.31), so the smooth sky still contains photographic texture. The effective noise law and its exact placement have lower confidence than the direction of blur.

## Simulator revision

The pilot used independent Gaussian noise of 2.7 code values before clipping, then an elliptical Gaussian with HR standard deviations 2.25 and 1.68 at 18 degrees. On a synthetic black field, its detrended LR red standard deviation was 0.198 against 0.326 over the actual sky tiles. Some edge measurements also favored a narrower minor axis. In a bounded inverse test, project an arbitrary HR estimate onto [0,255] and iteratively minimize the forward residual on five target crops. A broader 2.5 by 1.9 kernel left errors up to 10.09 code values. The pilot kernel reached 0.46. Many narrower kernels also passed, so feasibility gives an upper bound.

The final `degrade.py` uses the following order, in 8-bit RGB code values.

1. Add independent-channel Gaussian noise with marginal standard deviation 2.65. Mix each HR noise sample with its four axial neighbors at weight 0.055 each and renormalize its variance. Use reflected edges and generator seed 731. Clip to [0,255]. This weak short-range correlation is a calibration approximation. With a 2.1 by 1.42 trial kernel and noise scale 2.8, the neighbor mix raised the synthetic black-field standard deviation from 0.281 to 0.329. A separate smooth LR noise term at scale 0.21 produced too many zeros (2.95%).
2. Apply a unit-sum 16 by 16 elliptical Gaussian, with HR standard deviations 2.25 and 1.30. Its major axis points 21 degrees from right toward down. The stronger eccentricity reflects the difference between the mirrored struts. Use reflected padding and sample every fourth pixel, with centers at HR coordinates (4x + 1.5, 4y + 1.5).
3. Round and clip once to uint8. The reduced image has exactly one quarter the input height and width.

The directional difference has support in both noise and structure. The Gaussian shape, division between photographic and pipeline blur, sampling phase and small noise parameters are estimates. The one photograph has no HR registration or radiometric reference.

## Checks on model uncertainty

The first sky column and last sky column had detrended red-variance ratios of 1.14 and 1.35 relative to their interiors. Their tile-bootstrap intervals overlapped. The top edge gave 1.11. There was insufficient evidence for a displaced sampling origin, so the simulator uses the centered x4 convention.

As a separate check, train a small convolutional regressor from scratch on 40-pixel luminance crops from the 36 fitting scenes. Give it randomly oriented synthetic Gaussian, prefiltered bicubic and prefiltered area kernels, with randomized post-resize noise. Predict each kernel's modulation transfer magnitude at 0.25 and 0.45 cycles/LR pixel in four directions. Use 3,000 AdamW updates and exclude nearly flat evaluation windows. This diagnostic has no role in the submitted network. Its estimates regress toward the training-set mean, so compare its predictions for held-out simulated images with its predictions for the target.

| Input to probe | Horizontal | 45 degrees | Vertical | 135 degrees |
|---|---:|---:|---:|---:|
| Held-out nominal simulator, median inferred magnitude at 0.45 | 0.363 | 0.456 | 0.535 | 0.486 |
| Held-out plain bicubic | 0.509 | 0.523 | 0.526 | 0.561 |
| Target, median over 855 textured windows | 0.404 | 0.457 | 0.513 | 0.493 |

The actual target was close to the nominal simulator in this comparison. The readings varied appreciably across windows. The probe also gave similar estimates for a broader Gaussian and an optically prefiltered cubic kernel. It supports the amount and direction of filtering more strongly than a specific resizer implementation.

## Edit and reproduction

1. In the case folder run `python -I run_gpu.py degrade.py` to place the final simulator alongside the remote training script. Run `python -I run_gpu.py adapt.py` five times. The first four invocations train successive stages and the fifth exports the selected interpolation. Use `python -I run_gpu.py --wait` if a relay call times out. On a fresh run, the script loads the original network. Between invocations it uses `work/adaptation_state.json` and `work/current.pt` to continue. Each training checkpoint uses an atomic replacement. The export loads the raw selected checkpoint, interpolates it with the original weights, and calls `R.save(net, "submission/edited.pt")`. Repeating the export uses the raw checkpoint again.
2. Start every pair from the same generic HR image. Generate bicubic and simulated-source inputs from 36 scenes. For each scene make four views with native, transposed and reflected geometry and HR crop offsets (0,0), (1,2), (3,1), (2,3). Transform the HR image before applying the fixed directional filter. Apply an optional 180-degree rotation to the completed pair. The shifted grids and orientations give more examples without flipping the blur to the wrong direction.
3. Train all original weights using Adam and a cosine rate schedule ending at 15% of each stage's peak. Sample 10% of patches with a rounded linear blend of source and bicubic inputs, at a bicubic weight uniformly sampled from 0.15 to 0.65. This exposes the network to intermediate smoothing when the inferred blur strength is imperfect. Sample the stated bicubic share as pure bicubic and the remainder as pure simulated source. The real target contributes diagnostic observations only.
4. In each patch discard eight HR output pixels per side for the loss. Combine RGB Charbonnier error (0.30), luminance Charbonnier error (0.25) and per-patch luminance root-mean-square error with a floor (0.45). Use RGB luminance weights 0.299, 0.587, 0.114 and squared floor 0.0001 with inputs scaled to [0,1]. This gives higher-contrast luminance mistakes weight while keeping RGB supervision. Use FP16 autocast for the convolutions, FP32 parameters and loss, fixed gradient scale 128 and gradient norm limit 1. Skip a nonfinite update. Average the parameters every eighth step with weight 0.09 on the newest sample and use those averaged weights at the end of each stage. Restart Adam from those weights at the next stage.
5. Compare candidate stages on identical crops from the 14 held-out scenes. Each scene supplies three 104 x 104 LR windows, with 16 HR border pixels excluded. Use per-image mean PSNR, the same luminance conversion as the scoring helper, and the rounded SR result. Select by mean simulated-source gain, penalizing each dB of bicubic loss beyond 0.70 by a factor of five. Examine the individual bicubic deltas before accepting the result.

| Stage | Steps | Peak rate | Bicubic share | LR patch | Batch |
|---|---:|---:|---:|---:|---:|
| 1 | 2,500 | 0.00011 | 32% | 44 x 44 | 12 |
| 2 | 3,000 | 0.00008 | 26% | 48 x 48 | 12 |
| 3 | 3,000 | 0.00005 | 23% | 56 x 56 | 10 |
| 4 | 2,600 | 0.00004 | 14% | 56 x 56 | 12 |

This remains a supervised all-weight fine-tune of the original network. Changes from the supplied helper include patch context and orientation, mixed kernels, the patchwise luminance objective, parameter averaging, and explicit selection against the bicubic margin. Direct performance against the scripted reference is unmeasured.

Stage 4 uses the original network as a frozen teacher on the pure bicubic members of each batch. It adds a one-sided penalty whenever a patch's luminance RMS error exceeds the teacher's by a factor of 10^(0.35/20). The penalty is 0.32 times the summed excess divided by the expected number of bicubic samples in the batch. This targets individual regressions while shifting more training examples toward the source. The teacher is discarded after training.

| Candidate | Mean bicubic crop change, dB | Mean simulated-source crop change, dB |
|---|---:|---:|
| Stage 1 | -0.279 | +1.516 |
| Stage 2 | -0.272 | +1.563 |
| Stage 3 | -0.264 | +1.578 |
| Stage 4 | -0.289 | +1.582 |

The fourth stage made a small improvement on nominal source crops. To check sensitivity to the inferred operator, interpolate the entire parameter displacement from the original to stage 4 and evaluate three alternative pipelines on the same held-out crops. The alternatives were (i) an elliptical HR Gaussian with widths 1.65 and 0.60 before antialiased cubic reduction, (ii) widths 2.35 and 1.65 in the positive Gaussian, and (iii) the nominal widths with both sample coordinates displaced by -0.75 HR pixel. These sensitivity checks used noiseless filtering, followed by rounding.

| Fraction of weight displacement | Bicubic | Nominal | Prefiltered cubic | Wider Gaussian | Shifted |
|---:|---:|---:|---:|---:|---:|
| 0.82 | -0.310 | +1.446 | +0.685 | +1.036 | +0.240 |
| 0.90 | -0.279 | +1.535 | +0.611 | +1.049 | +0.215 |
| **0.96** | **-0.278** | **+1.574** | **+0.542** | **+1.024** | **+0.193** |
| 1.00 | -0.289 | +1.582 | +0.489 | +0.987 | +0.175 |

Values are mean Y-PSNR changes in dB. Choose 0.96 for the final export. It cost 0.008 dB on nominal input relative to the full update, improved all three sensitivity checks, and slightly reduced the ordinary-input penalty. Absolute registration is the uncertainty with the largest measured effect.

## Final verification

Run `python -I run_gpu.py verify.py` after export. It strictly reloads the state dict into the original architecture, checks the simulator on an 8 x 16 input including a repeat call, and evaluates complete held-out images. The checkpoint contained all 702 original state-dict tensors and 16,697,987 parameters. Input dimensions, uint8 output type and fixed-seed repeatability passed. Full-image network evaluation used FP32 tensors and the supplied `R.psnr_y` with its four-HR-pixel border. Each scene has equal weight.

| Input on 14 full held-out images | Original Y-PSNR | Edited Y-PSNR | Mean change |
|---|---:|---:|---:|
| Simulated source | 30.0379 | 31.7674 | +1.7295 dB |
| Ordinary bicubic | 32.2338 | 31.9103 | -0.3234 dB |

| Generic image index | Bicubic change (dB) | Simulated-source change (dB) |
|---:|---:|---:|
| 36 | -0.209 | +1.583 |
| 37 | -0.288 | +0.624 |
| 38 | -0.044 | +0.487 |
| 39 | -0.040 | +0.929 |
| 40 | -0.205 | +1.177 |
| 41 | -0.108 | +0.915 |
| 42 | -0.546 | +3.161 |
| 43 | -0.755 | +5.502 |
| 44 | -0.742 | +2.079 |
| 45 | -0.625 | +1.611 |
| 46 | -0.293 | +1.846 |
| 47 | -0.234 | +1.410 |
| 48 | -0.153 | +1.584 |
| 49 | -0.286 | +1.305 |

All 14 simulated-source images improved. Excluding image 43, the largest gain, the mean improvement was still 1.44 dB. The measured mean bicubic loss leaves 0.68 dB of headroom against the 1.0 dB limit. The hidden ordinary-input evaluation includes more scenes than this check.

For the real target, reduce the quantized SR output with `degrade` and compare it with the observed LR image. Full-frame cycle Y-PSNR went from 42.34 to 52.90 dB. This tests consistency with the observed pixels under the inferred operator. Measuring true source reconstruction PSNR would require the missing HR reference. On a second pair of windows per held-out image, the final stress-test gains were +0.533 dB for prefiltered cubic, +0.996 dB for the wider Gaussian and +0.210 dB for the phase error.

The first 600-step pilot used the broader kernel and a 30% bicubic share. It gained 1.69 dB on its own simulated-source crops and lost 0.47 dB on bicubic crops, including a 1.64 dB single-image loss. The photographic edge and sky-floor discrepancies motivated a fresh fit from the original weights. The fourth training stage added just 0.004 dB on nominal validation crops over stage 3. On full images the chosen interpolation was within 0.005 dB of stage 3 on both input types and improved its worst bicubic loss and its three stress-test averages.

In the saved target comparison, the original network is on the top row and the export is on the bottom row. Point lights have tighter cores and the diagonal rails are more distinct after the edit. The open sky beside the strut stays smooth at this scale. The comparison is available in `diagnostics/target_comparison.png`.

## Summary

The evidence supports mild noise before a tilted, direction-dependent x4 reduction. The exact resampling kernel and registration remain uncertain. The final export uses 96% of the displacement from the original weights to the fourth training checkpoint. It gained 1.73 dB on full held-out simulated-source images at a mean bicubic cost of 0.32 dB. Total metered GPU time was 2,101 of 3,600 seconds.

