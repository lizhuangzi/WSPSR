# Adapting the ×4 network to the camera samples

## Recover the observation model

1. Load the twenty RGB images with `R.targets()`. Keep the last ten of the fifty generic HR images (indices 40–49, zero based) out of all fitting and weight updates. Crop generic images at the bottom and right to multiples of eight. The original photographs have different content, so compare statistics across images and test pixel-level identities within each target.
2. Look for a sampling pattern. On the targets, the mean log10 ratio of maximum to minimum high-pass energy across the four pixel parities is 2.196 for red, 1.099 for green and 2.091 for blue. Ordinary bicubic gives approximately 0.016 for each. The target's high-frequency chroma-to-luma log power ratio is +0.072, compared with −1.133 for bicubic. These are large discrepancies even across unrelated scenes.
3. Retain red at even row/even column, blue at odd/odd, and green at the remaining sites. Reconstruct missing red and blue by the two nearest axial samples or the four diagonal samples, depending on parity. Reconstruct missing green from the four axial green samples. Reconstructing the target interiors from their own native samples costs 0.16 intensity levels mean absolute error, with a maximum of 0.75. Even where the two endpoint samples differ by more than 25 levels, the mean signed midpoint error in red and blue is within 0.001 of zero. This pins down the CFA layout and bilinear interpolation and gives strong evidence against a nonlinear tone curve or appreciable noise after interpolation. Reflection fits at the outer edge better than renormalizing the available neighbors.
4. Test quantization order. A quarter-level residual can arise when reconstructing from the already rounded native samples. About 0.6% of interior channel values have a three-quarter-level residual, and about half of the half-level ties have an even output. The comparison that rounded the bicubic image before mosaicing produced no three-quarter-level residuals. Carry fractional values through sampling and demosaicing, then round to eight bits.
5. Estimate the low-pass response **before** the mosaic. Direct bicubic followed by the correct CFA still gave target/model normalized luminance log powers of −3.362/−2.922 and −3.788/−3.323 in the 0.32–0.40 and 0.40–0.50 cycles/pixel bands. Point and ordinary bilinear decimation were further away. On the original green samples, measure the energy ratio of a third difference to a first difference along the diagonal lattice. The target mean was 4.27, compared with 5.75 for bicubic and 4.37 for a 1.6-HR-pixel Gaussian followed by area averaging. For an independent edge estimate, fit a slanted Gaussian step with free endpoints, angle, location and width to the measured green values. Of 112 high-contrast target fits passing the residual threshold, the 5th and 10th percentiles of width were 0.492 and 0.498 LR pixels. Wider edges include the scene's own softness. An initial Gaussian of width 2.15 HR pixels was slightly too soft on the sharpest edges. Use **2.0 HR pixels**, approximately 0.5 LR pixels, for the final fit.
6. Implement `degrade(hr)` as a normalized, separable Gaussian with 16 taps per axis centered halfway between HR pixels. Sample at coordinates `(4i+1.5, 4j+1.5)`, with replicated HR boundary values, then apply the RGGB model above and round. A Gaussian here describes the combined optical and resizing response. A narrower optical blur followed by pixel-area integration can give similar data. Absolute sampling origin, the exact prefilter shape, its boundary rule, and any tone operation before the CFA are less certain than the demosaicer. All native channels use all 256 levels across the target set. There was no compelling common white-balance shift or tone lookup to invert. The eight horizontal boundary-gradient means spanned only 5.32–5.40 levels, with no substantial JPEG block jump. No digital noise, compression or color transform was added to the model.

## Fit the weights

1. Start with `R.load()`. An early pilot used the 2.15-pixel model, 600 Adam steps and a mix of clean and mosaic pairs. On the ten complete held-out images it gained 3.41 dB on that simulator and lost 0.22 dB on clean input. Across the twenty center crops, mean native-sample reprojection RMSE fell from 3.98 to 1.81 levels. After checking the edge widths, restart from the original network for the 2.0-pixel model.
2. Make HR/simulated-source and HR/ordinary-bicubic pairs from the first forty generic images. At each training stage make a second version of every image with a random 0–7 pixel crop offset, optional 0.86× or 0.69× bicubic resize, modest exposure and channel gains, and an exponent in [0.9, 1.1]. These alter the training scene **before** either degradation. Sample original and augmented versions in about a 2:1 ratio. Use random aligned patches, simultaneous flips and transposition.
3. Train every weight. On paired samples the loss is 0.47 times mean absolute RGB error plus 0.53 times mean per-patch luminance RMS (RGB weights 0.299, 0.587, 0.114, squared floor 0.000025). This gives easy scenes a voice in the mean-PSNR objective. On the clean part of every batch add 0.32 times the absolute RGB deviation from the frozen original network. Ignore 12 HR pixels at each artificial patch boundary. Use FP32 parameters, FP16 convolution, fixed loss scale 64, fused Adam, gradient norm cap 1, a 24-step warm-up and cosine decay to 12% of each stage's initial rate. Average weights with update fraction 0.006 after the initial averaging warm-up. Save the average every 400 steps and at the end of each stage.


4. After 6,000 supervised updates, reproject the full outputs of all twenty real images through the fitted sensor. The mean per-image native-site RMSE was 0.964 levels, down from 2.869 for the original. After ordinary downsampling of the SR output, the red/green/blue log phase-energy ranges fell from 2.214/1.126/2.359 to 0.099/0.096/0.091. This checks that the edit both respects the observations and suppresses the artificial periodic structure.
5. Add two unpaired source patches per batch from target indices whose remainder modulo four is nonzero. Track the red-site parity through every crop, flip and transpose. Low-pass and resample the clamped prediction with the same 2.0-pixel kernel, then compare only the measured color at each site. Average the per-patch RMS with squared floor 0.000001, excluding three LR pixels at the edges, and add it to the loss with coefficient 0.22. Apply this term to both source-simulated and real patches. The five excluded targets still participate in the original pipeline diagnosis.
6. In the large-patch refinement, estimate the starting luminance RMS for each generic image and input type from five 60×60 LR patches. With a squared floor of 0.0001, call this estimate r. Weight patch luminance MSE by (0.045/r)^0.55/(2r). The paired loss in this refinement is 0.55 times that weighted MSE, 0.17 times the earlier patch RMS and 0.28 times absolute RGB error. The purpose is to weight images more like mean PSNR while retaining the higher-error pixels within each image.

| Stage | Steps | LR patch side | Clean / simulated / unpaired per batch | Initial learning rate | Seed |
|---|---:|---:|---:|---:|---:|
| 0 | 3,000 | 32 | 4 / 8 / 0 | 0.00018 | 121 |
| 1 | 3,000 | 36 | 3 / 9 / 0 | 0.00013 | 122 |
| 2 | 3,000 | 36 | 3 / 9 / 2 | 0.00010 | 123 |
| 3 | 2,400 | 44 | 3 / 7 / 2 | 0.00008 | 124 |
| 4 | 2,800 | 48 | 3 / 7 / 2 | 0.00006 | 125 |
| 5 | 2,200 | 56 | 2 / 8 / 2 | 0.000045 | 126 |

Each stage starts a fresh Adam optimizer from the previous averaged weights. Stages 4 and 5 use per-image weighting. Stage 5 uses a 24-HR-pixel margin to reduce the influence of artificial patch boundaries.

## Check the simulator

Compare `R.profile` over all twenty targets with the final simulator applied to forty training scenes. The mean absolute difference in standard-error units over 22 statistics was 0.85. The one statistic just outside ±2 was the fraction of used levels (target 0.896, simulator 0.944, z = 2.13). The images differed markedly in scene content and the target corpus did contain every level on native sites. This did not support adding a quantizer.

| Statistic | Targets | Simulator | Ordinary bicubic |
|---|---:|---:|---:|
| Luma spectrum, 0.32–0.40 cycles/LR pixel | −3.362 | −3.283 | −2.292 |
| Luma spectrum, 0.40–0.50 | −3.788 | −3.709 | −2.674 |
| High-frequency chroma relative to luma | 0.072 | 0.046 | −1.176 |
| Red/green fine-detail correlation | 0.462 | 0.469 | 0.926 |
| Green/blue fine-detail correlation | 0.474 | 0.460 | 0.914 |
| Green 2×2 log phase-energy range | 1.099 | 1.108 | 0.016 |


## Reproduce the checkpoint

In a fresh GPU case with no stage counter, run these foreground commands from the local case folder. The first command places the simulator beside the training script on the GPU. Run the second command six times, once for each row of the schedule. Each invocation records its completed stage in `work/adapt_stage.txt`. If the relay returns before a stage finishes, use the third command before starting the next stage.

```powershell
python -I run_gpu.py degrade.py
python -I run_gpu.py adapt.py
python -I run_gpu.py --wait
```

The six stages total 16,400 optimizer steps. The saved object is the averaged model's plain state dictionary at `submission/edited.pt` on the GPU. The teacher and the forward observation model are used during training only.

## Tests that informed the final choice

- Skip the extra optical filter and the resulting mosaic is too sharp. Point decimation and unfiltered bilinear decimation increased the discrepancy. A 2.4-pixel Gaussian followed by bilinear resizing gave excessive high-frequency attenuation. A narrower effective width fit both the native green measurements and the RGB profile better.
- Compare border interpolation and quantization alternatives using `boundary.py` and `fingerprint.py`. Normalizing a truncated demosaic kernel increased border errors. Rounding raw samples before interpolation lost the observed three-quarter-level residuals.
- After stage 5, fit a ridge update to the last 3×3 convolution on sampled paired training features. On the two held-out windows per image, half the update changed mean simulated-source PSNR by +0.0002 dB and ordinary PSNR by −0.0002 dB. The full update changed them by −0.0033 and −0.0043 dB. The submitted weights retain the gradient-trained readout.

## Verify ordinary-input quality and simulated-source recovery

Use `checks.py` with the saved checkpoint. It loads strictly into the original architecture, with 16,697,987 finite parameters. Small square and rectangular constant-color test images preserved RGB values, returned identical results on repeated calls, and had the required uint8 dtype and quarter-sized axes.

Measure `R.psnr_y` on complete images with its four-HR-pixel exclusion. To limit memory, infer 160×160 LR tiles with up to 20 LR pixels of surrounding context and discard the overlapping predictions. The table gives luminance PSNR in dB.

| Held-out HR | Simulated source, original | Simulated source, edited | Bicubic, original | Bicubic, edited |
|---|---:|---:|---:|---:|
| 40 | 25.681 | 28.724 | 30.080 | 30.054 |
| 41 | 27.606 | 30.402 | 31.603 | 31.558 |
| 42 | 35.693 | 42.238 | 43.976 | 43.795 |
| 43 | 35.623 | 44.130 | 48.074 | 47.885 |
| 44 | 21.273 | 25.137 | 27.030 | 26.737 |
| 45 | 21.872 | 26.490 | 27.926 | 27.678 |
| 46 | 24.370 | 28.326 | 30.043 | 29.860 |
| 47 | 24.772 | 27.837 | 29.026 | 28.941 |
| 48 | 19.236 | 22.281 | 24.194 | 24.202 |
| 49 | 26.372 | 29.673 | 31.109 | 31.000 |
| **Mean** | **26.250** | **30.524** | **32.306** | **32.171** |

All ten held-out scenes gained on simulated input. The held-out bicubic loss was 0.135 dB against the allowed mean loss of 1.0 dB. Across all fifty ordinary images, including the forty used in fitting, the mean changed from 31.238 to 31.281 dB. The worst individual loss was 0.293 dB, the median change was +0.004 dB, and the largest gain was 1.447 dB.

## Verify behavior on the real source

Run `source_check.py`. Super-resolve each complete target, pass its rounded HR prediction back through the sensor model, discard four LR border pixels, and compare the observed native color samples. Average the per-image RMSE in 8-bit levels. It fell from **2.869 to 0.304** on all twenty images, with a final signed bias of −0.004 levels. On the five targets excluded from the weight loss, it fell from **2.974 to 0.329**. Reprojection improved individually on every target.

Ordinary bicubic downsampling of the final HR predictions gave mean red/green/blue phase-energy ranges of 0.075/0.077/0.073, compared with 2.214/1.126/2.359 from the original network and 0.011/0.013/0.015 on ordinary held-out images. A small periodic residual remains. These measurements test fidelity to known sensor samples and suppression of the mosaic pattern. The source HR images are unavailable, so real-source HR PSNR remains unknown.

## Test sensitivity to the assumed prefilter and registration

Use `stress.py` on one 144×144 center window per held-out image. Keep the CFA fixed and vary the preceding downscale. Relative to the original network, the edit gained 4.08 dB with a 1.6-HR-pixel Gaussian plus area integration, 3.06 dB with a 2.3-pixel Gaussian plus centered bilinear sampling, and 4.03 dB with bicubic followed by a 0.5-LR-pixel Gaussian. Direct bicubic followed by the CFA gave a smaller 0.46 dB gain.

Registration matters more. Sampling at the top-left HR pixel of each 4×4 cell after a 2.1-pixel blur reduced the gain to 0.06 dB. As an independent check, `registration.py` compares the first inter-column or inter-row gradient with nearby interior gradients on native green sites, smoothing only parallel to the image edge. The target's mean log leading-to-trailing edge ratio was −0.002 ± 0.030 (standard error). Centered sampling with replicated padding gave −0.046 ± 0.032. Top-left sampling with reflective padding gave −0.205 ± 0.029, while top-left sampling with replicated padding gave −0.025 ± 0.033. This rules against the tested reflective top-left model but leaves a padding/offset ambiguity. The submitted model uses centered sampling.

## Summary

The observations support an RGGB sensor lattice and bilinear RGB reconstruction to within eight-bit rounding precision. A centered low-pass model with a two-HR-pixel Gaussian width fits the measured frequency response. The edited network gains 4.27 dB on the simulated source, loses 0.14 dB on held-out bicubic images, and reproduces the real native samples within 0.30 levels mean per-image RMSE.
The relay booked 3,391 of the available 3,600 GPU seconds, including diagnostics, training and verification.
