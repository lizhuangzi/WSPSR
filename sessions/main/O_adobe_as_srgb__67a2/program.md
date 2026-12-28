# Source adaptation of the ×4 RRDB network

## 1. Measure the source

1. Load all 20 source LR images. Use generic HR indices 0–37 for diagnosis and training. Reserve indices 38–49 for checkpoint selection and checks. Exclude them from pipeline fitting, gradient updates and readout regression. Crop the lower and right edges of generic HR images to multiples of eight before generating the two inputs.
2. Measure the luminance spectrum relative to its 0.02–0.08 cycles/pixel band, RGB high-pass correlations, horizontal and vertical detail, phase dependence, chroma energy, and RGB value occupancy. Across the 20 targets the highest radial band was −4.404 log10 units. Bicubic on the 38 generic scenes gave −3.175. The two intermediate bands at 0.24–0.32 and 0.32–0.40 were −2.363 and −2.949 on the source, versus −1.947 and −2.291 on bicubic.
3. Compare Gaussian prefilters of 1.6, 2.0, and 2.4 HR pixels followed by antialiased bicubic decimation. Their highest-band values were −3.993, −4.413, and −4.921. Check horizontal, vertical, and both diagonal directions on windowed 64-pixel LR blocks. Both diagonals were similar. The 85th-percentile slope of near-axis, high-contrast steps was about 0.52 of step height per pixel in the source. The 1.6- and 2.4-pixel candidates bracketed it. In an outer-minus-inner frame comparison, the paired change in the 90th-percentile edge slope was −0.027 ± 0.016 standard error on real inputs and −0.017 ± 0.014 on the model. This supported a single blur width across the frame. These measurements support additional approximately isotropic blur. They identify an effective width more confidently than a specific physical point-spread function or sampling phase.
4. Compare photometry using the same generic images under every candidate. A 2-pixel Gaussian alone gave mean lower/upper 0.1% RGB percentiles of 5.4/242.1, compared with 15.8/225.1 on the targets. Chroma spread was 18.4 versus 13.0. Across middle luminances the smallest channel on strongly saturated source colors was typically bounded well above zero. The empirical lower envelope across scenes was roughly 0.22–0.26 times luminance at levels 80–160. Generic images often reached zero in those bins. This supports desaturation. A blue patch in image 9 approached the upper RGB limit much more closely than a symmetric 0.78 saturation factor would predict. The exact color matrix, highlight handling, and original scene colors remain uncertain.
5. Test a first model with a 17% admixture of a 10-LR-pixel Gaussian neighborhood and 90% chroma retention. It fit the average profile, with mean absolute standardized discrepancy 0.70 versus 2.80 for bicubic on the first 30 generic images. It failed on individual extrema. Source image 0 had RGB [250,248,251] against a 12-pixel Gaussian neighborhood of [82,65,57]. Image 9 had [255,255,252] against [123,113,101]. Image 4 reached [3,3,3] against [104,103,107]. A fixed broad average compresses each of these too strongly. The first edited network also had conspicuously larger round-trip errors on some highlight-rich target crops.
6. Compare competing tone models using per-image gray percentiles, conditional intensity envelopes at multiple neighborhood widths, gradients stratified by brightness, and the rarest fractions of attainable black/white contrast. For example, for each local mean G at widths 2, 8 and 28 LR pixels, compute min[(Y+0.7)/(G+0.01), (255.7−Y)/(255.01−G)] per pixel. Compare its 0.02%, 0.2%, 2% and 10% quantiles. Also compare the 0.3% and 99.7% intensity quantiles within local-brightness bins. Compare the 20th, 50th and 80th percentiles of these per-image statistics across scenes. Normalize absolute differences by the target dispersion with a floor to avoid a rare, nearly empty brightness bin dominating the fit. Average the discrepancy over statistic families. A broad neighborhood blend with less weight at high contrast scored 0.24 on the pooled, standardized discrepancy. A tapered global mapping scored 0.25. Even- and odd-index image subsets preferred different variants. This motivates a conservative, smooth local approximation. Its exact radius, weight, and processing order have lower confidence than the blur.
7. Check candidates for extra operations. Adjacent-pixel differences had no consistent peak every eight pixels. Two-pixel phase energy, relative horizontal/vertical energy, interchannel phase offsets, and high-pass color correlations gave little evidence for blocking, a mosaic, shifted channels or directional motion. Whitened autocorrelation had no common remote peak, and reflected high-pass correlations were small. Quantization tests found no common pattern of missing interior RGB levels. Fine luminance power fell steeply without an obvious noise floor.

## 2. Generate paired inputs

1. In `degrade.py`, apply a separable 2.05-HR-pixel Gaussian and the ×4 antialias Keys cubic as one normalized convolution. Reflect indices at the boundaries, including on 8-pixel input sides. Sample at HR pixel centers 1.5, 5.5, and so on.
2. On that LR grid compute luminance `Y = 0.299 R + 0.587 G + 0.114 B` and its local mean `G` with a 32-pixel Gaussian. In 0–255 units let `D = G-Y` and `u = clip(Y/255,0,1)`. Set `a = 0.20 (0.18 + 0.82 [4u(1-u)]^0.22) exp(-0.5 [D/100]^2)` and `Ynew = Y+aD`. The two factors let nearly saturated patches and strong local extrema retain more of their contrast.
3. Return `Ynew + 0.78 (RGB-Y) (max(Ynew,0)+3)/(max(Y,0)+3)` rounded and clipped to uint8. The small denominator offset stabilizes very dark colors. This is a deterministic effective forward model. Unpaired samples cannot uniquely establish the optics, tonal operator, or order.
4. On the first 30 generic scenes the final model's mean absolute profile discrepancy was 0.72 versus 2.80 for bicubic. Fine-noise statistic, highest spectrum band and chroma spread were 3.36, −4.45 and 15.00, against target values 3.35, −4.40 and 13.04. Residual discrepancies include the low RGB percentile, 11.37 versus 15.75, and chroma spread. The extreme-pixel test carried more weight than the small change in the mean profile score. Check output size, dtype and repeatability, including 8×8, 8×40 and 72×8 inputs.

## 3. Edit the weights

Start from `R.load()`. Update the original convolution weights and biases, including all 23 RRDBs. Keep a frozen copy of the original to supply preservation targets on ordinary bicubic patches. Generate pairs from the 38 training scenes. For each scene use its original orientation and a seeded random combination of transposition and reflections, applied to HR before forming LR. The first pilot used the linear neighborhood model, bfloat16 training, and 2,100 steps. Its selected weights were replaced by a fresh fit from the original network after the extrema check.


1. For the fresh fit use 12 patches per update, with five ordinary bicubic patches and seven source patches. Train for 4,200 steps with 48×48 LR crops. Use Adam, fp16 autocasting with gradient scaling, norm clipping at 1.0, and cosine learning-rate decay from 1.05e-4 to 2e-5. The seed is 3100. On both domains use 35% mean absolute RGB error plus 65% per-patch luminance RMS error. Exclude 12 HR border pixels. Weight patches by the square root of 0.032 divided by their detached luminance RMS plus 0.005, clipped to [0.65,2.2]. This gives accurate, high-PSNR patches enough influence while retaining texture-rich samples.
2. On bicubic patches blend the HR loss with 35% loss to the frozen original prediction. Exponentially average all trainable weights every eight steps, with decay rising to 0.93. Select among averaged checkpoints using three 88×88 LR crops per held-out image. Combine crop squared errors within each image and then average dB across images. Require mean bicubic change ≥−0.72 dB and retain the largest simulated-source gain. Inspect the individual bicubic changes. A high-PSNR image lost 7.44 dB on the pilot's step-600 crops. Averaging, patch weighting and bicubic distillation brought the worst crop-set loss to 0.74 dB at the fresh fit's selected step 3,850.
3. Resume from that selected checkpoint for 3,200 steps with 60×60 LR crops. Use 12 patches including four bicubic, learning rate 4e-5 to 7e-6, teacher fraction 0.40, 32-pixel HR loss margin, and seed 3101. For the second orientation of each training image vary HR gamma over [0.88,1.14] and gain over [0.94,1.07]. Generate both inputs from the resulting HR. On those orientations vary the low-frequency difference between the source and bicubic inputs by a factor in [0.65,1.28] and the remaining detail difference by [0.91,1.09]. A 15×15 LR box defines the low-frequency part. The larger range reflects greater uncertainty about the tone operation.
4. Add a loss of weight 0.18 on the ordinary LR image recovered by bicubic downsampling of the source prediction. The clean LR image is known for each synthetic pair. Evaluate the exact 16×16 separable cubic kernel on interior pixels. Use 30% absolute RGB and 70% luminance RMS error. This supervises recoverable low-frequency information even where exact HR texture is ambiguous.


5. The step-1,600 checkpoint of the second fit gained 4.29 dB on whole held-out images under the source model and lost 0.27 dB on ordinary bicubic. The same weights lost 0.74 dB on a plausible milder source (1.65 HR pixels of blur, 83% chroma, no tone compression). They lost 0.70 dB on ordinary crops when the HR scene itself was preblurred by 0.8 pixels, and 19.55 dB when preblurred by 1.6. That last comparison changes the HR reference to the soft scene. It exposes false sharpening on inputs that can look much like the source.
6. For the final 2,400-step fit use eight 80×80 LR patches, with three ordinary and five source patches, seed 3102, a 48-HR-pixel margin, and learning rate 4e-5 to 4e-6. One ordinary patch per batch comes from a generic HR scene softened before bicubic downsampling, using two seeded Gaussian widths drawn from [0.75,1.35] and [1.35,1.95]. Retain the ordinary teacher loss with fraction 0.42 and the clean-LR recovery loss with weight 0.14. For 66% of the augmented orientations, mix the model-made input with a weaker optical-only variant. Draw its HR blur width from [1.6,2.2], chroma factor from [0.77,0.87], and mixing weight for the tone-processed image from [0,0.75]. The original orientation always uses the exact forward model.
7. One of the five source patches comes from a real target. Form its pseudo-label from the preceding network's four rotated and unrotated predictions, averaged in the original coordinates. Re-degrade the consensus, high-pass the observed-minus-predicted LR residual by subtracting a 7×7 mean, clamp each channel to ±3 levels, and bicubically upsample 65% of that residual into the pseudo-label. Give this patch 0.55 times its usual loss weight. The correction uses the better-established spatial evidence and leaves the uncertain low-frequency tones to paired supervision. No real HR labels are used.
8. For final-stage checkpoint selection include 0.24 times the gain on the milder source in the objective. The nominal gain must remain within 0.30 dB of the entering checkpoint or improve, and the ordinary bicubic guard still applies. Inspect the additional global-tone and wider-blur alternatives separately.
9. Try calibrating the existing last convolution with ridge regression. Sample 100 batches of six 64×64 patches from training images, half bicubic. Regress the HR residual on a subsampled grid of the 3×3 input activations, including bias. Blend ordinary HR targets with 45% original predictions and weight easier patches more strongly. Try relative ridge strengths 0.0003 and 0.003 and update fractions 0.30, 0.65, and 1.00. Require an improvement on simulated-source validation, bicubic preservation, and checks on the mild alternative and real-input round trip before replacing the previous weights.


The third fit selected its step-40 averaged checkpoint. Further steps reduced training loss but scored lower on the joint validation criterion. Its mildly blurred alternative went from −0.74 to +0.20 dB. The first readout regression improved simulated-source crops by up to 0.055 dB and lowered the real-crop cycle error, but the selected candidate failed the mild-source preservation check. Its update was discarded.

Interpolating every edited weight 1–15% of the way toward the original weights raised the mild-source score but reduced nominal-source PSNR and increased the error on strongly softened ordinary scenes. The full learned weight change was retained. A final readout experiment separately weighted ordinary, nominal-source, soft-ordinary and optical-only residuals. It included bicubic teacher targets in the soft-ordinary group and checked all four domains before saving.

That final calibration also stayed out of the submission. Even its smallest tested update gained 0.17 dB on the mild source and 0.72 dB on the strongly softened ordinary stress test at a cost of 0.14 dB on nominal-source crops. Increasing its weight worsened that tradeoff. The saved state is the step-40 averaged checkpoint from the third fit.

## Verification

Strictly reload the saved state dictionary into a fresh original architecture and check that all 16,697,987 parameters are finite. For the full-image test use the same 12 held-out HR scenes for both networks. Round and clip RGB predictions, compute studio-range luminance PSNR with a four-HR-pixel border, and average per-image dB. Run 144-LR-pixel output tiles with 20 LR pixels of overlapping input context. This evaluates the full interior with a small finite-context approximation at tile joins.

For each of the 20 real LR images, restore the complete image, run the proposed forward operator on the result, and measure luminance RMSE over the LR interior in 8-bit levels. Also downsample the restoration with ordinary bicubic and compare its high-pass luminance and chroma energy to the observed LR. These measurements check the direction and size of the edit on real observations. Real-source HR PSNR remains unmeasured.

The original weights scored 31.966 dB on ordinary bicubic and 26.406 dB on model-made source inputs. Their mean real-image round-trip RMSE was 5.950 levels. The paired comparisons below use the supplied original weights. The hidden evaluation set and a head-to-head score against the scripted reference remain unmeasured.



| Test | Original | Edited | Change |
|---|---:|---:|---:|
| Ordinary bicubic, 12 whole images, Y-PSNR | 31.966 dB | 31.695 dB | −0.271 dB |
| Nominal source model, same 12 whole images, Y-PSNR | 26.406 dB | 30.584 dB | +4.178 dB |
| Mild blur and desaturation, no tone compression, validation crops | 27.205 dB | 27.407 dB | +0.202 dB |
| Tapered global tone curve, validation crops | 23.379 dB | 26.192 dB | +2.812 dB |
| Wider 2.4-pixel blur variant, validation crops | 24.410 dB | 27.433 dB | +3.024 dB |
| Real source, 20 whole images, mean round-trip luminance RMSE | 5.950 levels | 1.945 levels | −4.005 levels |

Whole-image Y-PSNR changes by held-out generic image were:

| Generic index | Bicubic Δ dB | Source-model Δ dB |
|---:|---:|---:|
| 38 | −0.040 | +2.626 |
| 39 | −0.051 | +3.420 |
| 40 | −0.108 | +3.339 |
| 41 | −0.257 | +3.417 |
| 42 | −0.515 | +7.131 |
| 43 | −0.472 | +8.159 |
| 44 | −0.801 | +3.120 |
| 45 | −0.407 | +3.597 |
| 46 | −0.170 | +4.135 |
| 47 | −0.172 | +3.520 |
| 48 | −0.051 | +3.774 |
| 49 | −0.201 | +3.900 |

Leaving out any one image gave a mean bicubic change between −0.291 and −0.222 dB and a mean simulated-source gain between +3.816 and +4.319 dB. All 20 real images had lower round-trip error after the edit. The edited per-image RMSE ranged from 1.20 to 3.22 levels, with a mean signed residual of −0.38. The recovered LR fine-luminance RMS and chroma RMS were 1.85× and 1.28× the observed source values. The corresponding ratios for the original network were both 1.00.

The deliberately softened ordinary inputs remain the clearest limitation. On crops, the mean bicubic losses were 0.55 dB for 0.8-HR-pixel preblur and 11.82 dB for 1.6-pixel preblur. In this test the reference is the preblurred HR itself. A uniformly soft scene can resemble source blur and trigger excess sharpening. These stress cases and the unknown true source tone curve limit extrapolation from the ordinary and model-made validation means.

## Reproduction

In a fresh case work directory, submit `degrade.py` once to make it importable beside the training script. Then submit `adapt.py` three times in order. Each invocation runs one bounded training stage. The program records the next stage in `work/adaptation_stage.txt`, checks validation milestones, and writes the selected state dictionary with `R.save(model,"submission/edited.pt")`. A further invocation after completion runs verification. Submit the files in this order.

```powershell
python -I run_gpu.py degrade.py
python -I run_gpu.py adapt.py
python -I run_gpu.py adapt.py
python -I run_gpu.py adapt.py
```

If the runner returns while a submission is queued or running, use `python -I run_gpu.py --wait` to finish that invocation before submitting the next stage. The model uses the original architecture and a single forward pass at inference. Teacher predictions, rotation averaging, and validation alternatives are used during adaptation and checking only.



## Summary

The measurements support extra blur and reduced color and luminance contrast. The effective model uses a 2.05-HR-pixel Gaussian, ×4 antialiased sampling, and neighborhood-dependent tone compression that tapers at extremes. Mixed-pair training and real-image consistency checks produced a single verified state dictionary. On the held-out whole images it gained 4.18 dB on the modeled source and lost 0.27 dB on ordinary bicubic. The runner charged 3,319 of 3,600 GPU seconds including diagnostics, rejected trials and the final strict-reload verification.
