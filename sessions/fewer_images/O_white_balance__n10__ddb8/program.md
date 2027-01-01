# Source adaptation of the 4x RRDB network

## Reproduce the edit

1. In the case directory run `python -I run_gpu.py degrade.py` to place the source model beside the GPU scripts.
2. Run `python -I run_gpu.py adapt.py`. If the relay returns while it is running, use `python -I run_gpu.py --wait`. The program starts from `R.load()` and writes `submission/edited.pt` on the GPU. A checkpoint is usable before the last training step.
3. The end of `adapt.py` reloads the saved file with strict key and shape matching and runs the checks below. The network accepts ordinary RGB tensors directly. The context calculation, color correction, and super-resolution path all reside in the original convolution weights and biases.

## Infer the source model

4. Compare luminance spectra, high-pass channel correlations, 2-by-2 phase energy, directional power, intensity histograms and RGB endpoint counts. Use whole source images for the endpoint tests. Different scenes make a comparison of mean brightness alone unreliable.
5. Use a centered, antialiased 4x Keys bicubic reduction in RGB code-value space. The six source log-power bands relative to the low-frequency band were -0.93, -1.51, -1.96, -2.31, -2.65 and -3.10. Plain bicubic gave -0.96, -1.50, -1.90, -2.24, -2.61 and -3.11 over 30 generic scenes. The correlation peak between green and each other high-pass channel stayed at zero displacement on every source image. Adjacent-pixel differences showed no common jump at the 8-pixel boundary. The two-pixel phase measures were small. These tests support a similar spatial passband. They have little power to distinguish neighboring antialias kernels. I found no repeatable reason to add heavy blur, block compression, channel displacement, Bayer-phase artifacts, or independent noise.
6. In the implementation, extend the HR image symmetrically, resize in floating point, and clip the result into [0,1]. Raise each channel to 1.30, multiply RGB by (233/255, 1.00, 1.10), clip and round once to uint8. The strongest evidence is the red endpoint. The ten red maxima in source order were 233, 218, 232, 231, 208, 200, 207, 231, 231 and 233. The red plateau on image 9 persisted while green and blue varied. Eight images reached blue 255. Images 4 and 8 peaked at 254 and 249. A cool white balance is plausible, but clipping hides the exact blue gain. I used a diagonal gain model because the data did not identify a stable cross-channel matrix.
7. Estimate the tone shape using colored edges as a check on the brightness distributions. For horizontal and vertical pixel triples at spacings 1 and 2, project the center color onto the RGB line between the endpoints. Project the derivative of power-law interpolation onto the perpendicular plane. Regress the perpendicular residual onto this direction, using the median per image and excluding clipped endpoints. At derivative-norm cutoffs 0.005, 0.012 and 0.025, the across-scene median coefficients were (-0.49, -0.33, -0.17) on the source, (-0.12, -0.02, 0.08) on ordinary bicubic, and (-0.36, -0.29, -0.24) with a post-resize exponent of 1.30. At exponent 1.30 the mean green median on modeled inputs was within 0.13 standard errors of the target mean median. These estimates depend on the scene and its earlier processing. The exponent, the exact resize kernel, and the position of the tone curve relative to resizing remain uncertain.
8. Look for consistent missing integer levels inside the red range and shared fine-scale structure in RGB histograms across disjoint sets of scenes. An 8-bit lookup-table search over exponents and gains did not replicate from even to odd target images. The fine-scale RGB histogram correlation between those splits was about 0.003. This motivated retaining fractional precision between resizing and photometry. Across the 22 statistics in `R.compare`, mean absolute z was 0.60 for the model and 0.66 for bicubic. The modeled fraction of levels used was 0.945, versus 0.892 on the source and 0.967 on ordinary inputs. The model still reached red 233 on 25 of 34 generic scenes, compared with 2 of 10 source scenes. This limits confidence in highlight behavior. Adding a post-resize blur with even 0.025 of the separable one-dimensional weight on each neighboring tap reduced the maximum center-minus-neighborhood mean at red 233 to 27.7 codes on the simulated scenes. It reached 59.1 codes on the source. I retained the sharper pipeline.

## Write the weights

9. Use generic images 0-33 for fitting. Keep images 34-49 out of gradient updates, teacher fitting and channel-selection statistics. Make ordinary pairs with `R.bicubic` and source-like pairs with the delivered `degrade`. Use the first eight source images for unpaired domain examples. Their approximate inverse-tone versions are weak examples for learning the appearance of ordinary patches. They supply no HR supervision.
10. Train the small local feature extractor for 7,200 AdamW steps. Each batch contains 20 pairs of 64-by-64 LR patches. Include matched scenes in both domains, channel swaps, modest variations in exposure and saturation, horizontal flips, and sub-code dither. One output estimates evidence for source photometry. Optimize binary cross-entropy plus a paired ranking loss. The second output predicts the log RMS luminance error made by the original network on known bicubic pairs. Train this output with a smooth L1 loss over local averages. Start at learning rate 0.0017 and multiply it by 0.38 at steps 4,000 and 5,900. The second estimate limits edits on smooth inputs, where small tone errors cost the most PSNR.
11. Reserve eight of the 64 trunk features and selected internal dense-block features. Estimate input Gram matrices from 24 batches of eight 36-by-36 training patches. Select channels by their outgoing weight energy and the variance that other channels cannot explain. Before removing a channel from the SR path, regress its input onto the retained channels and fold the coefficients into the consuming convolution. Use a ridge of 0.00001 times the mean Gram diagonal.
12. Write a local domain test and a context calculation into the reserved features. Spatial averages carry the learned evidence and difficulty scores. Bounded sums in 3-by-3 convolutions propagate two flags. A red value of 234 or more rules out the modeled source within a 252-LR-pixel radius. A near-saturated blue channel with a cool cast supports the source within a 144-pixel radius. The input to that test in 8-bit codes is B + (B - G)/16, with a short ramp from 254.25 to 254.75. This threshold is an empirical domain test. A weak blue excess alone cannot identify the original HR color. In the absence of the red flag, the gate is `clip(min(0.24 + 0.36*S, 0.13 + 0.26*Q) + 1.06*B, 0, 1)`. Here S is the pooled source score, Q the pooled difficulty, and B the blue flag. The leaky-ReLU units implement the minimum and clipping. 
13. In the upsampling convolutions, interpolate RGB and evaluate a piecewise-linear approximation to the inverse tone change. Use knots at 0, 0.025, 0.12, 0.36, 0.68, 233/255 and 1. Apply the gate with a centered three-strip piecewise-linear approximation to multiplication. Add the result through the original output convolution with gain 0.94. The release contains one state dictionary.
14. Distill the remaining SR features from the original network and train against known HR luminance. Use 2,380 Adam steps, 10 LR patches of side 48 per step, a cosine learning rate from 0.000112 to 0.000007, and gradient-norm clipping at 1. Seven examples have HR targets. The other three include smoothed inputs, modeled inputs and unpaired source patches for matching the original network. Give accurate teacher reconstructions more weight. Also match local means to protect flat fields. The loss combines robust teacher error (0.57), local-mean error (0.16) and normalized squared luminance error against HR (0.27). Validation informed the gate calibration. All training patches came from the fitting split.

15. Calibrate the local estimator for 1,000 additional steps with ordinary and modeled patches and synthetic nearly uniform fields. Give the uniform fields a low difficulty target. Refine the SR path for 1,050 steps on natural pairs, teacher outputs and nearly uniform patches from the training palette. Include a loss on the worst 2.5% of flat-field errors. Finally, calibrate the last two SR convolutions for 2,400 inexpensive steps using 5-by-5 feature patches from gray levels, sampled training colors and natural textures. Fit uniform RGB where the color stays constant. Anchor natural patches to their previous SR predictions. This step addresses errors small enough to matter mainly after 8-bit rounding.

## Check the saved network

16. Reload `submission/edited.pt` strictly into the original architecture. The saved file is 67,004,212 bytes. All 702 state-dict entries matched, and all 16,697,987 parameter values were finite. Four HR sizes (8x8, 8x24, 24x40, 256x384) produced deterministic uint8 RGB arrays with both dimensions reduced by four.

17. Compare the original and edited networks against the known HR on images 34-49 with `R.psnr_y`. Each full image has equal weight. Crops run through the network independently and therefore also test how much the edit relies on context. The two random tests use four crops per scene, with NumPy seed 932. The table gives mean luminance PSNR in dB. The same HR serves as truth for both input pipelines.

| LR input extent | Bicubic original | Bicubic edited | Change | Modeled original | Modeled edited | Change |
|---|---:|---:|---:|---:|---:|---:|
| Full image | 31.4803 | 31.0265 | -0.4538 | 22.8362 | 27.7022 | +4.8660 |
| Center 128x128 | 29.8247 | 29.2649 | -0.5598 | 21.8971 | 25.4449 | +3.5478 |
| Random 96x96 | 34.8168 | 34.0662 | -0.7506 | 23.0717 | 27.4045 | +4.3328 |
| Random 64x64 | inf | inf | -0.6523 on 62 finite pairs | 23.5373 | 26.7673 | +3.2300 |

Two 64x64 crops of image 42 yielded exact luminance for both networks. The finite-pair change excludes those two. Full-image bicubic changes, in image order from 34 to 49, were -0.044, -0.190, -0.135, -0.010, -0.026, -0.174, -0.046, -0.068, -0.613, -4.412, -0.526, -0.415, -0.268, -0.110, -0.045 and -0.178 dB. Image 43 accounts for more than half of the summed loss. All 16 full modeled images improved, by 0.077 to 12.298 dB. The observed full-image ordinary mean leaves 0.55 dB of margin against the 1 dB limit. Performance on the larger unseen set remains unmeasured. Gate calibration used these validation scenes, which also limits how strongly this result can predict that score.

18. Feed each complete target LR image through both networks. Degrade each reconstructed image and measure RGB mean absolute error to the supplied LR, omitting a three-LR-pixel border. The unit is one 8-bit code value.

| Target | Original cycle error | Edited cycle error |
|---|---:|---:|
| t00 | 13.600 | 2.244 |
| t01 | 6.389 | 2.565 |
| t02 | 15.494 | 4.302 |
| t03 | 19.824 | 2.903 |
| t04 | 18.464 | 13.178 |
| t05 | 18.079 | 10.789 |
| t06 | 19.203 | 9.755 |
| t07 | 12.977 | 4.592 |
| t08 | 18.940 | 18.792 |
| t09 | 19.101 | 4.435 |
| Mean | 16.207 | 7.355 |

The red veto remained off across all ten target images. Blue support covered an average of 60.5% of the pixels. Output luminance rose by 10.41 codes on average. Image t08 had no blue support and changed by only 0.13 luminance codes. These checks establish the direction of the edit and its agreement with the inferred forward model. Real-source HR was unavailable, so they cannot establish real-source PSNR. Comparing the compiled red and blue masks with explicit radius tests on four controls gave a maximum mismatch of 0.00195% of pixels.

19. The final from-scratch training and evaluation used 1,165.3 GPU seconds. All diagnosis, trials, rebuilding and file checks together used 3,534 of 3,600 GPU seconds.

## Trials that changed the program

- A 241-update all-weight Adam pilot mixed ordinary and modeled pairs and also matched the original network on clean inputs. At the final step it gained 4.71 dB on modeled center crops but lost 2.23 dB on ordinary crops. One ordinary scene lost 15.06 dB. This prompted explicit domain gating.
- Averaging a red-limit violation across a large neighborhood missed isolated violations. A first version of the compiled branch lost 2.63 dB on 160-LR-pixel ordinary center crops. A snow scene had a genuine bicubic red maximum of exactly 233 and a blue maximum of 253. This exposed the weakness of using the red ceiling alone. I changed to propagation of individual red violations, separate positive evidence from blue saturation, and a difficulty-dependent limit on ambiguous inputs.
- On the random 96-pixel crop stress test, the first compiled two-flag model lost 1.37 dB. Most of the loss came from an almost uniform flower background. The original network sometimes rounded every output pixel correctly. I introduced flat-field calibration and centered the piecewise product in the output head. A least-squares change to the last convolution alone worsened the random-crop result and was discarded.
- A classifier trained on locally normalized high-frequency traces distinguished its training scenes but failed to separate previously unseen source scenes consistently. A synthetic kernel classifier also confused nearby antialias kernels. Neither justified adding a spatial restoration operation. Independent three-channel power fits to edge triples often hit the search boundaries even on ordinary controls, so I retained one shared exponent.

The red ceiling is the best-supported part of the diagnosis. The delivered model combines bicubic-like sampling with a shared tone curve and a cool cast. The edit restores tone most strongly where the surrounding image supports that diagnosis and retains the original architecture.

