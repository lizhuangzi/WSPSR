# Adapting the x4 network

Run `python -I run_gpu.py adapt.py` from the case folder. The program starts from `R.load()` and writes the selected state dict to `submission/edited.pt` on the GPU machine. Inference takes the original RGB input directly.

1. **Measure the mismatch.** Compare `R.profile` on all 20 target images with the first 30 generic images downscaled by `R.bicubic`. Include all scenes equally. The targets include sky, stonework, foliage, fur and smooth backgrounds. The luminance power deficit grew toward the finest scales. Across eight orientations, target power at 0.34-0.48 cycles/pixel relative to 0.10-0.21 was about 0.3 log10 units below ordinary bicubic. Average cross-channel offsets were within 0.012 LR pixels of zero, and gradient magnitude varied little with position modulo eight. Individual intensity ranges varied considerably. The evidence supports restoring fine detail. It gives little basis for a shared color, tone or position adjustment.

2. **Construct an output guide from each observed LR image.** Add 0.17 times the four-neighbor negative Laplacian to each RGB channel, with edge replication. Limit the result to an envelope around the observed neighboring values. Use the 5-by-5 minimum and maximum in low contrast areas and interpolate toward the 3-by-3 extrema as the 5-by-5 range grows from 0.06 to 0.24 on the unit scale. Allow an extra 0.002 plus 1% of the envelope width at each end, then clip to the unit interval. Pass this image through the frozen original network to form a pseudo-HR label. The student always receives the actual target LR pixels. This guide is a detail prior and supplies no HR ground truth.

   | Mean relative log10 luminance power | 0.08-0.16 | 0.16-0.24 | 0.24-0.32 | 0.32-0.40 | 0.40-0.50 | 0.50-0.71 |
   |---|---:|---:|---:|---:|---:|---:|
   | Ordinary bicubic LR | -0.962 | -1.496 | -1.897 | -2.241 | -2.614 | -3.107 |
   | Target LR | -0.999 | -1.641 | -2.145 | -2.597 | -3.082 | -3.776 |
   | Target guide input | -0.962 | -1.534 | -1.953 | -2.317 | -2.711 | -3.238 |

   Frequencies are cycles per LR pixel, relative to the 0.02-0.08 band. Unrestricted strengthening at gain 0.16 approximately matched the spectrum but increased edge overshoot from 8.6% to 14.8%. Gain 0.21 raised it to 17.6%. For this check, select nearly axis-aligned transitions spanning at least 12% contrast, normalize 11-sample profiles by the difference of their endpoint averages, and measure excursion beyond the endpoint range. The final envelope lowered overshoot to 11.6% and brought the median largest one-pixel step to 67.2% of edge contrast, close to the ordinary 65.8%. These statistics depend on the scenes and edge selection.

3. **Reserve validation images and rehearse ordinary SR.** Hold target indices 3, 8, 13 and 18 out of weight fitting. For the first 30 generic HR images, pair ordinary x4 bicubic inputs with a reference made of 65% clipped original-network prediction and 35% true HR. The first term preserves the trained reconstruction, while the second rewards fidelity. Reserve generic images 30-49 from all weight updates. Use two fixed 112-by-112 LR windows per image for checkpoint comparisons, with images 30-39 as the ordinary selection set. Use full images for the final checks. Generate full-image predictions in 176-pixel LR tiles with 24 pixels of context and store the stitched output in half precision.

4. **Fit the readout and reconstruction layers.** Starting from the original weights, fit the last 3-by-3 convolution by ridge regression on 40 target and 20 ordinary crops of side 56. Use a ridge coefficient of 0.00015 times the mean Gram diagonal and zero the requested residual in a 12-HR-pixel margin. Next train the trunk's final convolution and the four reconstruction convolutions at model indices 3, 6, 8 and 10. Use Adam for 800 steps, six target and four ordinary crops of side 48 per batch, random flips and transposes, and seed 491. Use a Charbonnier RGB loss plus 0.6 times the luminance loss, smoothing constant 0.003, a 12-HR-pixel loss margin, gradient norm limit 1 and cosine learning-rate decay from 0.0001 to 12% of that value. Keep the eligible checkpoint with the largest held-out target-guide PSNR gain. The program writes an early usable checkpoint.

5. **Give easy ordinary images more influence.** In the first, unrestricted-guide trial, the readout alone lost 0.70 dB on ordinary validation crops. Head training improved the target fit, but its 800-step checkpoint still cost 0.52 dB on 20 full ordinary images, with one loss of 2.74 dB. Repeat the fit with the bounded guide and refine the reconstruction layers together with RRDBs 17-22 for 1,600 steps on 64-by-64 LR crops. Retain the six-to-four sampling ratio. Add a squared ordinary error (luminance plus 0.25 times RGB) divided by each training image's original luminance MSE plus 0.0001. Weight this term by 0.012. It makes edge errors on high-PSNR images count more. Use a 16-HR-pixel margin, Charbonnier constant 0.002 and cosine decay to 8% of initial rates 0.00004 for the reconstruction layers and 0.000015 for the six blocks. Compare refinements at steps 400, 900 and 1,600. Rank eligible candidates by held-out target-guide PSNR gain plus three times the mean ordinary PSNR change and 0.7 times its 10th percentile. Require the ordinary mean change to exceed -0.75 dB.


6. **Check the saved checkpoint on the source.** Refinement step 1,600 won the selection rule. On the four excluded target images its crop PSNR against the guide improved by 4.92 dB. Across all 20 complete images, mean guide PSNR rose from 34.90 to 39.69 dB, with gains on every image (3.43 to 6.57 dB). The mean absolute change in each image's mean luminance was 0.18 on a 0-255 scale, and the largest was 0.72. As a separate check of the output itself, project the SR images to a common LR analysis scale with standard bicubic and remeasure the spectrum. The edited output reached -2.728 and -3.308 in the two finest bands, up from -3.084 and -3.782. This narrows the measured gap to ordinary images while keeping the coarsest band's change to 0.042. Actual source HR accuracy remains unknown.

7. **Verify ordinary inference.** Load the saved state dict strictly into a fresh original network and run each held-out bicubic input as one full image. All 702 state tensors loaded. Of the 16,697,987 parameters, 4,465,975 differed from the original. Against true HR, mean luminance PSNR went from 31.645 to 31.497 dB. The mean change was -0.148 dB and the median was -0.048 dB. On images 40-49, which were excluded from the checkpoint rule, the mean was -0.171 dB. One image lost more than 1 dB. These are sample results for the 20 held-out images.

   | Generic index | Y-PSNR change, dB | Generic index | Y-PSNR change, dB |
   |---:|---:|---:|---:|
   | 30 | -0.091 | 40 | +0.022 |
   | 31 | -0.504 | 41 | -0.085 |
   | 32 | -0.039 | 42 | -0.235 |
   | 33 | -0.010 | 43 | -1.141 |
   | 34 | -0.006 | 44 | -0.124 |
   | 35 | -0.007 | 45 | -0.006 |
   | 36 | -0.037 | 46 | -0.073 |
   | 37 | -0.466 | 47 | -0.040 |
   | 38 | +0.002 | 48 | +0.026 |
   | 39 | -0.088 | 49 | -0.056 |

The first saved fallback used a small ordinary-only readout update. The delivered program recreates the selected source adaptation from the original network independently of that fallback. Bounded detail restoration improved the target frequency profile, and difficulty-weighted rehearsal left 0.85 dB of margin on the measured ordinary mean.
