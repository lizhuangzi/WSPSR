# Adapting the x4 network to the source

## Reconstruct the imaging pipeline

1. Load all 20 LR images with `R.targets()`. Reserve generic image indices 38 through 49 (zero-based, in `R.fit_hr()` order) for network validation. Use the other 38 for pipeline comparison and training. Crop generic images at the bottom and right to multiples of eight.
2. Measure horizontal and vertical luminance differences at each of eight grid phases. At the boundary after pixel seven, the source mean absolute differences were 1.351 and 1.320 times their respective all-phase means. Bicubic-only images had ratios of 1.002 and 1.006. The source's fine red/green and green/blue correlations were 0.990 and 0.986, compared with 0.919 and 0.893 on the initial bicubic sample. These are signatures of block coding and reduced chroma detail.
3. Compute an orthonormal DCT on aligned 8 by 8 blocks of full-range luminance. For each frequency search for a spacing that concentrates the coefficients near integer multiples. Observed spacings included 19 at DC, 13 at (0,1), 15 at (1,0), 12 at (0,2), 35 at (3,3) and approximately 74 at (0,7). Together these identify the standard JPEG luminance table at quality 41. Nearby qualities 40 and 42 disagree at several entries. This is the highest-confidence part of the diagnosis. The preserved coefficient lattice places JPEG at the LR end of the pipeline.
4. Compare four resizing candidates on the training scenes, applying a standard quality-41 JPEG round trip to each. In all six normalized luminance spectrum bands, centered antialiased bicubic was within 0.74 estimated standard errors of the source. For the highest band, source, bicubic plus JPEG, area plus JPEG, non-antialiased cubic plus JPEG, and Gaussian blur (1.4 HR pixels) plus area and JPEG gave -3.340, -3.428, -3.308, -2.576 and -3.735 log power relative to the low band. Also measure the fraction of a high-contrast monotone edge's total seven-pixel step occurring in its strongest central difference. For each horizontal and vertical seven-sample line require a normalized endpoint difference above 0.19, total variation below 1.12 times that difference, and the strongest of six differences at zero-based index three. Average the two directional quantiles per image. The 95th percentile averaged 0.572 on the source, 0.605 for bicubic, 0.619 for area and 0.681 for non-antialiased cubic. The extra blur fit this edge statistic (0.564) but lost too much high-frequency luminance power. Area remained plausible. Use centered bicubic as the working estimate.
5. Implement `degrade(hr)` with a separable 16-tap antialiased cubic kernel, symmetric boundary extension, sampling at HR coordinates (1.5 + 4i, 1.5 + 4j), and rounding and clipping to uint8. JPEG-encode and decode in OpenCV at quality 41 with its default 4:2:0 chroma sampling. Return RGB. The log high-frequency chroma-to-luminance ratio was -2.297 on the source and -2.294 on this model, compared with -1.135 on bicubic alone. This supports ordinary JPEG chroma handling. The exact upstream resampling filter and registration are less certain than the JPEG table.
6. Check for other changes before adding them. Fine-detail correlation, signed skew, bright/dark detail ratio, two-pixel phase and directional detail were all close after JPEG. The source occupied fewer intensity levels (0.947 versus 0.991 of the available codes on average) and its highlights varied substantially by scene. The conspicuous pooled color-histogram peak came largely from one image's flat RGB (230,220,218) area. Several other images reached 255. These measurements did not identify a repeatable tone curve, cast, independent noise level, or additional blur. The model leaves those effects out. Unpaired sets cannot establish the original exposure of an individual photograph.


## Edit the network

1. Make a preliminary checkpoint with 100 steps of `R.finetune` at 0.00008 on JPEG pairs from 24 training images plus bicubic pairs from 16. The main experiment below starts again from `R.load()`. Keep an unmodified copy as the bicubic teacher.
2. Train all weights in the original architecture. For the first phase draw ten 48 by 48 LR patches per update, seven from JPEG pairs and three from clean bicubic pairs. Use both the original and a rotated, offset view of each training image, plus paired random flips. A fresh patch is drawn for every example. Ignore the outer 12 HR pixels when computing training loss to limit crop-boundary effects.
3. Use 0.8 times per-patch luminance RMSE plus 0.2 times RGB mean absolute error against HR. Compute luminance with full-range RGB weights (0.299, 0.587, 0.114). Add 0.40 times luminance RMSE against the original network's predictions on the clean patches. The teacher anchors behavior on ordinary input, including details a short fine-tune might erase. Small floors inside the square roots stabilize nearly flat patches. Use fused Adam with its default betas, FP16 forward convolutions with FP32 weights, loss scale 128, and unit gradient-norm clipping. Warm up for 25 steps and cosine-decay each phase to 12% of its peak learning rate. Phase one uses 3,600 updates and a peak of 0.00016.
4. Average weights every fourth update, giving the latest weights a fraction max(0.055, 4/step). Select the averaged checkpoint giving the highest mean synthetic luminance PSNR on the validation crops, requiring a mean bicubic loss of at most 0.65 dB. Save with `R.save`. Evaluation uses two fixed 112 by 112 LR crops per scene, pools their squared errors before converting to dB, and then averages the twelve scene scores. Selection uses a 28-HR-pixel border. The full-image check uses the specified four pixels.
5. Inspect the first main edit. On complete held-out scenes it gained 1.324 dB on modeled source input and lost 0.141 dB on bicubic. On aligned crops from the 20 real images, its downsampled output reduced the ratio of across-JPEG-boundary to within-block differences from 1.316 for the original network to 1.011. Its mean JPEG round-trip PSNR was 42.04 dB. The original can reproduce the compressed pixels exactly on some crops simply by retaining their block edges. Use deblocking and consistency together. The bicubic margin and imperfect forward consistency motivated a second phase.
6. In phase two use 3,100 updates at a peak of 0.00009, 56 by 56 LR patches, eight modeled source pairs, two bicubic pairs, and two additional unpaired patches from the real source per batch. Give each generic scene a third training view with a modest resize and exposure change applied to the HR reference before generating either LR input. Reduce the clean teacher coefficient to 0.24. Maintain the same checkpoint eligibility rule.
7. On the two real patches penalize excursions outside the observed JPEG luminance quantization intervals. Align crops to the source block grid, bicubic-reduce the predicted HR with antialiasing, and transform luminance in 8 by 8 blocks. Estimate each interval center by rounding the observed coefficient to the nearest multiple of its Q41 table entry. Allow half a quantization step plus a 1.5-coefficient-unit tolerance. Skip the outside ring of blocks and blocks touching RGB codes below 3 or above 252. Add 0.40 times the normalized RMS excess. This supplies a measured constraint without inventing an HR label for the real patch.
8. The best second-phase checkpoint came at update 1,800. Continuing to update 3,100 improved clean crop PSNR slightly but reduced modeled-source crop PSNR, so keep the earlier weights. On full images this checkpoint raised the modeled-source gain to 1.360 dB with 0.184 dB of bicubic loss. Mean target round-trip PSNR rose to 44.65 dB while the block-boundary ratio stayed close to one (1.021).
9. In the third phase keep the interval constraint and clean anchoring. To expose the network to more JPEG block alignments and quantization decisions, make the eight synthetic patches in each batch afresh from the training HR images. Randomize the crop, orientation and offset into the encoded patch. Resize before encoding 22% of the time and apply a mild exposure/gamma change before encoding 65% of the time. Both changes also apply to the HR supervisory image. Mix the HR label with 22% of the frozen teacher's prediction on the corresponding pristine bicubic input to reduce the influence of high-frequency detail that JPEG discarded. Run 3,200 updates at a peak of 0.00007. Use the previous best as the score to beat.

## Reproduction

In a fresh GPU case containing the provided images and model, run the following commands from the local case folder. The first command uploads the degradation function. Each subsequent invocation runs one training phase and records its completion in `work/adapt.next` on the GPU machine. The third phase includes the full-image, source and alternate-kernel checks. A further invocation with all phases completed runs the checks alone.

```powershell
python -I run_gpu.py degrade.py
python -I run_gpu.py adapt.py
python -I run_gpu.py adapt.py
python -I run_gpu.py adapt.py
```

Wait for each phase to finish before starting the next. If the launcher returns a queued or running status, use `python -I run_gpu.py --wait`. The reproducible training path starts from the original network and does not depend on the preliminary checkpoint.


## Final checks

1. Reload the selected phase-three checkpoint (update 3,000) strictly into a fresh original network and check every tensor for finite values. All 702 state-dict tensors loaded, totaling 16,697,987 parameters. The artifact is `submission/edited.pt` on the GPU machine.
2. Evaluate the complete held-out scenes with 192-pixel LR tiles, a 24-LR-pixel context halo and the four-HR-pixel scoring border. Every held-out scene improved with the source model. The largest ordinary-input loss was 0.397 dB. The 12 scenes were held out of training and their crops were used for checkpoint selection, so the benchmark population can differ.

| Generic image index | Source model, original | Source model, edited | Bicubic, original | Bicubic, edited |
|---:|---:|---:|---:|---:|
| 38 | 27.750 | 28.233 | 30.498 | 30.475 |
| 39 | 26.193 | 26.875 | 30.032 | 29.950 |
| 40 | 25.968 | 26.761 | 30.081 | 30.069 |
| 41 | 27.681 | 28.395 | 31.603 | 31.563 |
| 42 | 36.355 | 39.289 | 43.978 | 43.771 |
| 43 | 35.697 | 39.240 | 48.069 | 47.866 |
| 44 | 21.945 | 23.370 | 27.030 | 26.735 |
| 45 | 23.066 | 24.574 | 27.928 | 27.531 |
| 46 | 24.988 | 26.311 | 30.042 | 29.967 |
| 47 | 25.037 | 26.303 | 29.027 | 28.949 |
| 48 | 19.987 | 20.794 | 24.194 | 24.208 |
| 49 | 26.525 | 27.695 | 31.109 | 31.019 |
| **Mean Y-PSNR (dB)** | **26.766** | **28.153** | **31.966** | **31.842** |

3. Test sensitivity to the uncertain kernel on a separate central crop of each held-out scene. Replacing bicubic reduction with area averaging before the same JPEG codec gave 24.552 dB for the original network and 26.080 dB for the edit.
4. Check the codec image by image. All 20 source images individually selected Q41 from Q39 through Q43. Mean DCT lattice concentration at Q41 was 0.925 for the source and 0.921 for the model. Centered bilinear 2x chroma upsampling predicts that an even-to-odd chroma difference equals the average of its two neighboring odd-to-even differences. Horizontal and vertical RMS residuals were 0.64 and 0.49 chroma codes on the source, versus 0.68 and 0.54 on synthetic images. Both directions support 4:2:0 subsampling.
5. Check aligned 160 by 160 crops from all 20 real images. The input block-boundary ratio was 1.342. Projecting each SR image back to LR by bicubic reduction gave 1.316 for the original network and 1.022 for the edit. The edited JPEG round trip averaged 43.99 dB across these crops. Pooling squared errors instead gave 42.50 dB, versus 59.68 dB for the original network that retained much more blocking. On aligned 144-pixel target crops the edited interval loss averaged 0.212 DCT units, close to the 0.200 numerical floor. These measure deblocking and agreement with the observed data. Source HR accuracy itself cannot be measured from these images.
6. The extra Gaussian prefilter and the non-antialiased cubic candidate failed the spectral comparison. Several later training checkpoints also failed to improve the held-out score. The last 200 updates of the third phase lowered modeled-source crop PSNR from 27.070 to 27.068 dB, and the selection rule kept update 3,000.

**Summary.** The measured source codec is quality-41 JPEG with 4:2:0 chroma. Antialiased bicubic is the working x4 reduction model. Training with paired generic scenes, bicubic teacher predictions and real-image JPEG constraints gained **1.387 dB** on full modeled-source holdouts at a mean bicubic cost of **0.124 dB**. The runs used **2,499 GPU seconds** of the 3,600-second budget.
