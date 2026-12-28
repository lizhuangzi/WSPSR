# Source adaptation for 4x super-resolution

Run `python -I run_gpu.py adapt.py` from the case folder. The script starts with `R.load()` and saves the selected state dict as `submission/edited.pt` on the GPU machine.

1. **Establish a reference.** Keep generic images 32 through 49 out of gradient updates and pseudo-label construction. Use images 0 through 31 to characterize ordinary bicubic input. Give each scene equal weight when averaging statistics. Use the 20 real target inputs directly. Four target scenes (3, 8, 13 and 18, zero-based) also stay out of gradient updates.

2. **Identify what needs correcting.** The contact sheet showed colored grain in smooth areas, including sky. Fine red-green correlation averaged 0.493 on the targets and 0.923 on ordinary input. Green-blue correlation was 0.482 versus 0.904. High-frequency chroma power relative to luminance was 0.92 log10 units higher on the targets. Mid-to-high luminance frequencies were weaker. This supports grain and softer edges across these scenes. The small phase effects and overlapping brightness ranges across different scenes gave little reason to alter pixel registration or exposure. The exact source pipeline and original tones remain uncertain.

3. **Construct a clean reference for each observed target.** Collect overlapping 6 by 6 RGB patches every two pixels. For each patch find 16 similar nearby patches with low-frequency-weighted DCT distance. Transform each group across color, space and matching patches. Hard-threshold the coefficients for an initial image, then use that image to guide Wiener shrinkage of the original coefficients. Give more weight to groups supported by fewer coefficients and combine overlapping patches with a Kaiser window. Use a shrinkage scale of 7/255, guided by fine variation in quiet target patches. Apply this procedure only to observed targets. It removed 5.56 to 6.53 RGB levels RMS across the 20.

4. **Restore edge contrast before generating the 4x labels.** Measure the peak luminance step over one pixel divided by the seven-pixel contrast at strong, approximately axis-aligned edges. Take the median within each scene, then average across scenes. The ordinary reference was 0.575, compared with 0.499 on observed targets and 0.433 after denoising. A broad unsharp mask at strength 1.2 brought the median to 0.551 but still left the two highest luminance bands about 0.31 and 0.36 log10 units low. Use a more compact correction. For each cleaned image let D be the difference from its four-neighbor average. Add 0.85 D plus 0.75 times the difference of D from its own four-neighbor average. Limit the correction to 0.18 in either direction and excursions beyond the 3 by 3 neighborhood range to 0.025. The resulting slope was 0.567 and each of the six mean spectrum bands was within 0.11 log10 units of the generic reference. These are distributional checks across different scenes.

5. **Refine the flat regions.** In a first joint fit of 1,250 steps, the edited output had sharper edges but still showed 0.88 levels of flat-area luminance variation RMS when reduced to input size. Check the references themselves. On smooth areas the compact sharpening reference measured 1.165 levels RMS. Average the two-pass denoiser over the four offsets of its stride-two patch grid. Scale the sharpening correction by local contrast, ramping linearly from zero at 1.5 levels to full strength at 5.5 levels. Compute contrast as the square root of mean channel variance in a 7 by 7 window. The four-offset average alone reduced the flat-area RMS to 1.120. Contrast weighting reduced it further to 0.677, while the edge slope stayed at 0.563. Use these refined references for the final labels in step 6.

6. **Build the training pairs.** Feed the restored target to the original super-resolution network in four orientations. Undo each orientation, average the outputs and quantize the result to eight-bit RGB. Pair this 4x label with the observed target. The four orientations reduce directional variation in the teacher. For ordinary data, use true generic HR with its own R.bicubic input. The input side of every source pair comes directly from an observed target.

7. **Edit all layers jointly.** Start from the supplied weights. At each step draw six random 48 by 48 input crops from generic training scenes and six from target training scenes, uniformly by image. Flip and transpose each pair together. In each group minimize 0.55 times the mean per-crop luminance RMSE (with 0.000002 added under the square root) plus 0.45 times RGB mean absolute error. Omit a 16-pixel HR border from the loss. The luminance term emphasizes the scoring channel, RGB constrains color, and equal group weighting keeps ordinary inputs in training. Use Adam, a gradient-norm cap of 1, seed 1701 and 1,800 steps. Warm up over 75 steps to a peak learning rate of 0.00005 and apply cosine decay to 12% of peak. I tried warmup because the first trial lost 4.61 dB on one high-PSNR generic scene at step 75 despite a mean loss of 0.43 dB. Warmup alone did not fix the early regression. The new step-75 checkpoint lost 5.88 dB on that scene and was rejected. Continued mixed training brought the individual losses back inside the selection margin by step 250.

8. **Select and verify the weights.** At steps 75, 250, 500, 850, 1250, 1550 and 1800, score two fixed 96 by 96 input crops per held-out image. Discard a 32-pixel HR margin before calling R.psnr_y. Among candidates with a generic mean loss below 0.50 dB and every single-image loss below 1.15 dB, select the best mean agreement with the four held-out target labels. Load that state into a fresh original architecture with strict key matching and check for finite parameters. Run the complete network on each full generic validation image and compare against its true HR using R.psnr_y. For each full target, bicubically reduce the output back to input size to measure grain, edge slope and broad luminance changes. Define flat areas by a 9 by 9 luminance standard deviation below 3.5 levels in the single-offset denoised input, excluding the darkest and brightest pixels. Measure flat-area grain as the RMS residual from a 3 by 3 mean.

An early last-layer ridge fit on 24 generic center crops supplied a usable first checkpoint. Blending in 65% of the update changed held-out center-crop PSNR from 30.290 to 30.279 dB. I started the source-specific training from the original weights.



## Measured results

The final selection was step 1,800. On the four target scenes excluded from training, mean crop Y-PSNR against the restoration labels rose from 30.10 to 36.56 dB. Those labels measure agreement with the chosen restoration. True source HR and its PSNR remain unknown.

| Full-image check | Original | Edited |
|---|---:|---:|
| Mean Y-PSNR on 18 bicubic holdouts, dB | 31.506 | 31.419 |
| Flat-area grain on all 20 targets, levels RMS | 4.771 | 0.743 |
| Flat-area grain on four held-out targets, levels RMS | 4.785 | 0.612 |
| Normalized edge slope on all 20 targets | 0.500 | 0.556 |
| Agreement with the input in 32 by 32 luminance block means, levels RMS error | 1.742 | 0.533 |

Flat-area grain fell on every target. In these regions the regression slope of output-minus-guide on observed-input-minus-guide fell from 0.994 to 0.055. This measures transfer of the fine residual relative to the denoised guide. Edge slope moved closer to the ordinary-input reference of 0.575.

The full-image mean bicubic loss was **0.087 dB**. The largest loss was **0.396 dB**, on image 44. Each entry below is edited minus original Y-PSNR in dB.

| Image | Change | Image | Change | Image | Change |
|---:|---:|---:|---:|---:|---:|
| 32 | -0.001 | 38 | -0.016 | 44 | -0.396 |
| 33 | -0.020 | 39 | -0.020 | 45 | -0.165 |
| 34 | -0.030 | 40 | -0.018 | 46 | -0.115 |
| 35 | -0.112 | 41 | -0.037 | 47 | -0.084 |
| 36 | -0.073 | 42 | -0.139 | 48 | +0.020 |
| 37 | -0.027 | 43 | -0.252 | 49 | -0.079 |

The saved state dict reloaded with all 702 tensors matching the original keys and shapes. All 702 tensors contained updates. A 32 by 32 input produced a finite 128 by 128 RGB output. Total GPU time across analysis, trials, training and verification was 1,114 seconds.

The adaptation reduced luminance grain and restored edge contrast directly through the network weights. The 18-image bicubic check leaves a 0.913 dB margin against the requested mean-loss limit on this sample.

