# Adapting the x4 RRDB network

1. **Set aside validation scenes.** Number the images from `R.fit_hr()` from zero. Reserve indices 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42 and 46. Crop from the bottom and right to multiples of eight. Use the other 38 HR scenes as training labels. Use the single real LR only for unpaired diagnosis and checks.

2. **Measure the noise before choosing a spatial filter.** The LR is a 510 by 336 night photograph with a large smooth sky. In its top 43 rows, the normalized diagonal difference of each 2 by 2 green and blue block has standard deviations 6.84 and 6.89 on the 8-bit scale. Their kurtoses are 3.02 and 3.00. All three between-channel correlations in these differences have magnitude below 0.009. Flat midtone blocks elsewhere give similar estimates and near-zero nearest-neighbor residual correlations. Dark red clips at zero, giving a smaller observed standard deviation. This is strong evidence for nearly white, additive, independent LR noise with sigma about 6.9. Applying appreciable smoothing after the noise would correlate adjacent samples.

3. **Fit the spatial response.** Start with centered antialiased Keys bicubic x4 plus noise. Fit straight step edges at subpixel positions. For 54 target segments the 10th, 25th and 50th percentiles of fitted Gaussian edge width were 0.42, 0.51 and 0.77 LR pixels. These overlap noisy bicubic controls. Absolute spectra vary greatly with the subject, so compare 32 by 32 patches that match on three coarse frequency bands, orientation strength, asymmetry, edge concentration and clipping. Predict four finer log band powers from the 48 nearest patches of training scenes. On 464 sufficiently textured, matched target patches, bicubic plus noise overpredicted all four bands. Mean squared log-power error was 0.721, versus 0.228 with a 1.5-HR-pixel Gaussian preblur and 0.399 with a 3-pixel preblur. Area averaging gave 1.118. Controls on the 12 reserved scenes verified that this test responds to added blur. An eight-direction comparison found a similar deficit at every angle. A 1.75-pixel preblur removed most of it. These checks motivated replacing the first spatial model.

4. **Generate synthetic source LR.** In `degrade.py`, convolve each HR channel with a normalized isotropic Gaussian of sigma 1.8 HR pixels, symmetrically extending the edges. Reduce by four with a centered, separable 16-tap antialiased Keys cubic kernel. Round and clip to the byte range. Add independent Gaussian noise of sigma 6.9 in byte units, then round and clip again. The seed is fixed. The effective low-pass response has moderate support from the data. The split between optical blur and the resizing filter, subpixel alignment and intermediate rounding have much weaker support. Many operators have similar transfer functions. The fit assumes centered sampling and uses a neutral color response.


5. **Check competing explanations.** Adjacent-pixel differences varied from 10.30 to 10.83 byte levels across the eight horizontal phases and 10.41 to 10.66 vertically, with no dominant eighth boundary. Two-by-two phase-energy log ratios were 0.007 to 0.014. I found no persuasive block-compression or Bayer periodicity. Thirteen relatively clean, informative colored edges supported ordinary color-space mixing. The median robust edge-fit cost was lowest at mixing exponent 1 among 0.55, 0.75, 1, 1.35, 1.8 and 2.2, while the mean mildly favored 1.35. The photographed subject explains the blue sky and its red-channel clipping. These observations give little basis for reversing a global tone curve or color cast. A spatially uniform color transformation is especially difficult to identify from one unpaired photograph.

6. **Train the weights.** Load the original RRDB network with `R.load()`. Update all weights using Adam, norm clipping at 1, mixed-precision forward/backward passes and gradient scaling. Restart Adam for each stage and cosine-decay the rate to 15% of its initial value. Reflect or transpose aligned LR/HR patches through all eight square symmetries. Exclude 12 HR pixels on each side when computing losses. Keep a frozen original network to supervise a fraction of the clean examples. Every optimization step includes ordinary bicubic examples with true HR labels. The teacher penalty is mean absolute output difference on those examples. Save a usable state dictionary every 450 steps and again at stage completion.

   | Stage | Steps | LR patch | Batch | Clean patches per batch | Initial rate | Clean teacher weight |
   |---|---:|---:|---:|---:|---:|---:|
   | 0 | 450 | 40 | 10 | 3 | 0.00012 | 0.30 |
   | 1 | 2000 | 48 | 10 | 2 | 0.00010 | 0.12 |
   | 2 | 2600 | 48 | 12 | 3 | 0.00012 | 0.12 |
   | 3 | 3000 | 48 | 12 | 3 | 0.00010 | 0.09 |
   | 4 | 2400 | 64 | 10 | 3 | 0.000075 | 0.10 |
   | 5 | 2200 | 64 | 10 | 3 | 0.000055 | 0.10 |

   In stages 0 and 1, learn the noise removal first on the initial bicubic-plus-sigma-7 model. In stage 2, switch to the revised forward model and retain approximately 14% sharp noisy examples among the source patches. One quarter of source examples come from precomputed model output. The rest get fresh noise. Use 0.65 times mean per-patch luminance RMS (with variance floor 0.00012 inside the square root) plus 0.35 times mean absolute RGB error, plus the clean teacher term. The luminance weights are 0.299, 0.587, 0.114.

   In stages 3 and 4, sample generic HR labels at their native scale with probability 2/3 and at a reduced scale otherwise. Use registered mixtures of sharper or broader low-pass responses for a minority of noisy examples to cover uncertainty in the inferred blur. Add occasional partial desaturation and affine brightness/contrast changes to both the HR and noise-free source patch before drawing fresh noise. These are training augmentations. The nominal forward model still has one fixed response. In the last half of each stage, average the weights every ten steps with exponential update coefficient 0.06. Stage 4 increases the patch size and introduces a squared luminance error term weighted by inverse running scene MSE. This more closely approximates equal weighting of images in mean dB. The absolute RGB loss and clean teacher loss remain active.

7. **Compare models on reserved crops and the real target.** Use three fixed 88-by-88 LR crops per held-out image, remove a 16-pixel HR border, and average luminance PSNR by scene. The stage-1 denoising model scored 28.906 dB on the revised source model. Stage 2 scored 30.019 dB, compared with 27.108 for the original. On entirely unblurred noisy input, stage 2 lost 0.28 dB against the specialist sharp-noise model, but still gained 2.48 dB against the original. Stage 3 changed nominal performance little (30.033 dB). It broadened the training distribution. Synthetic posterized grayscale controls had finite stage-3 bicubic losses of 0.30 to 0.73 dB across 11 images. A constant crop made the dB difference undefined for the twelfth. Reduced-scale grayscale photos lost 0.087 dB on average.

   The boundary-gradient test for the absolute sampling phase was inconclusive. The top side had too little coherent signal, and several simulated scenes also had unstable boundary ratios. I kept centered registration.

   On the real target, also compare the restored image, reduced by its model's noise-free filter, to the observed LR. Estimate Stein's risk using symmetric half-level random perturbations in 64-pixel tile interiors. Exclude near-clipped channels based on surrounding intensities. With sigma 6.9, approximate mean RGB squared error in byte units was 53.87 for the original network rendered with bicubic, 7.15 for the sharp-noise specialist with bicubic, and 7.05 for stage 2 rendered with the revised blur. The corresponding luminance estimates were 23.59, 7.49 and 7.52. This supports denoising but does not resolve the exact blur. It is an LR consistency check, not real-source HR PSNR.


8. **Refine a single predictor.** Stage 4 reached 30.069 dB on modeled-source crops. An eight-way rotation/reflection ensemble of that same checkpoint reached 30.122 dB. To transfer some of the gain into the requested architecture, freeze the stage-4 model and train stage 5 against true HR plus a small consistency penalty. For each noisy minibatch, transform the same inputs two ways, predict with the frozen model, undo each transformation and average the predictions. Add 0.12 times RGB Charbonnier error to this average, with epsilon 0.006. Native-scale HR labels make up four fifths of this stage. Compare the final parameters, the preceding checkpoint and their halfway interpolation using source PSNR with a 0.12 dB clean guard relative to stage 4. Deployment uses one ordinary forward pass.

9. **Calibrate the final RGB convolution.** On 260 fresh minibatches of 10 training patches, collect the input features of the final convolution and the RGB residual against HR. Take a stride-five subset of interior HR pixels with random phase. Fit a 3-by-3 filter and bias update by weighted ridge regression using the normal equations. Weight each patch by inverse luminance MSE with a (3.5/255) squared error floor. Set ridge strength to 0.0004 times the mean non-bias Gram diagonal. Try update fractions 0, 0.35, 0.70 and 1. Require at least 0.002 dB modeled-source improvement over the current selection and at most 0.08 dB additional clean loss against the zero update.

   The halfway blend of stages 4 and 5 scored 30.0730 dB on modeled-source crops, versus 30.0686 and 30.0705 at the endpoints. Its clean score was 32.6566 dB. The full readout solve added only 0.0014 dB and cost 0.0048 dB on clean input, below the prespecified improvement threshold. I kept the blended checkpoint with its trained readout. Distillation and readout calibration supplied little additional gain.

10. **Reproduce the run.** In a fresh GPU case with the supplied assets, first submit `python -I run_gpu.py degrade.py` so the function is importable. Then submit `python -I run_gpu.py adapt.py` eight times, waiting for completion of each stage before the next call. If the relay reports a running job, use `python -I run_gpu.py --wait` until it completes. The adapter begins with the original weights when the stage cursor is absent. Stages 0 through 5 train, stage 6 checks the readout and stage 7 verifies the submission and its forward model. The cursor in `work/adapt_next.txt` advances only after a successful stage. For a retry it restores the saved stage input. Training seeds are 8101 plus the stage number. The readout solve uses seed 9955. The program writes the state dictionary with `R.save` to `submission/edited.pt` on the GPU machine.

11. **Verify complete images and the saved artifact.** Reload the saved state dictionary strictly. All 702 entries have the original shapes and finite values, covering 16,697,987 parameters. The saved file is 67,004,468 bytes. Run each complete held-out frame through both networks in native float32, with the same four-pixel HR border exclusion and byte rounding as `R.psnr_y`. Average the per-image dB values.

   | Input | Original Y PSNR | Edited Y PSNR | Mean change |
   |---|---:|---:|---:|
   | Modeled source | 27.064 | 29.879 | +2.815 dB |
   | Ordinary bicubic | 32.375 | 32.190 | -0.185 dB |

   | Held-out image | Source change, dB | Bicubic change, dB |
   |---:|---:|---:|
   | 2 | +8.012 | -0.569 |
   | 6 | +0.437 | -0.040 |
   | 10 | +1.038 | -0.037 |
   | 14 | +3.447 | -0.164 |
   | 18 | +1.062 | -0.062 |
   | 22 | +1.333 | -0.105 |
   | 26 | +3.435 | -0.302 |
   | 30 | +2.672 | -0.252 |
   | 34 | +0.497 | -0.037 |
   | 38 | +0.954 | -0.021 |
   | 42 | +8.961 | -0.352 |
   | 46 | +1.927 | -0.277 |

   The mean clean loss leaves 0.815 dB of margin on these scenes. The largest individual loss was 0.569 dB. In the final clean stress test, pooling squared errors across crops before converting to dB gave finite results for all scenes. Posterized grayscale inputs lost 0.404 dB on average and reduced-scale grayscale inputs lost 0.078 dB. Performance on the hidden evaluation set remains unmeasured.

   On the real image, forward-projecting the edited SR gave near-zero average residuals in green and blue (0.19 and 0.12 byte levels) and a larger 1.43-level red residual in this heavily clipped channel. Projected sky detail SD fell to 0.28, 0.26 and 0.32 levels for RGB. The fitted red transition on the left support sharpened from 0.615 to 0.301 LR pixels of Gaussian width in the SR. Its fitted midpoint moved 0.011 LR pixels and its contrast changed from 116.7 to 114.8 byte levels. Projecting the SR back through the blur gave width 0.671 and contrast 122.1, showing a small residual edge mismatch. Approximate target LR signal risk fell from 23.59 to 7.42 squared luminance levels. The final matched-patch log-power error was 0.173 for the sigma-1.8 forward-model approximation, compared with 0.721 without preblur. None of these target checks uses an HR reference.

**Summary.** The strongest finding is independent noise of about 6.9 levels after downsampling. The fine-detail deficit supports a modest, nearly isotropic low-pass filter. Its exact kernel and registration are uncertain. The final single-network edit gained 2.815 dB on 12 held-out full images from the fitted model and cost 0.185 dB on ordinary bicubic input. Total GPU time booked for diagnosis, training, trials and verification was 2,979 seconds.
