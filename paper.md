# UAF-Net V6 for multicoil knee MRI reconstruction with five-slice attention

## Abstract

We developed UAF-Net V6 for retrospective 4× reconstruction of multicoil knee MRI. A frozen physics-based network and a coil-sensitivity refiner produce features for a five-slice attention model. We trained on 156 volumes and selected epoch 12 on 19 validation volumes. The final estimator averages four aligned magnitude predictions. On 19 held-out volumes comprising 711 slices, it achieved 38.894 dB mean volume PSNR, 0.9284 SSIM and 0.00566 NMSE. Its paired gain over the three-slice V5 baseline was 0.114 dB (95% bootstrap interval 0.087–0.141). Pretrained VarNet reached 40.316 dB on the same masks. Flip dispersion provided poor coverage of reference intensities. Our results support a modest improvement in magnitude fidelity over V5. Measurement consistency after the final magnitude correction remains unverified.

## Motivation

The [fastMRI benchmark](https://arxiv.org/abs/1811.08839) provides raw multicoil measurements for retrospective acceleration studies. [MoDL](https://arxiv.org/abs/1712.02862) incorporates an iterative solver into a learned reconstruction, and [end-to-end variational networks](https://arxiv.org/abs/2004.06688) learn sensitivity estimation and iterative updates. We study whether five-slice refinement improves magnitude fidelity over a three-slice baseline. The initial reconstruction uses calibration-derived sensitivities, which the subsequent refiner updates. Our question is whether gains against a magnitude reference coincide with closer agreement with complex multicoil observations.

## Methods

### Final reconstruction at 4×

![UAF-Net V6 inference path](results/v6/architecture.png)

We trained UAF-Net in stages and assembled the selected weights into a single inference model. One checkpoint contains the physics-based backbone, sensitivity refiner and five-slice magnitude estimator. The first two stages remained frozen during training of the final head. The three-slice V5 model initialized the core of this head. Its predictions are needed only for the baseline comparison.

Each slice contributes five channels formed from the V4 and V2 magnitudes, undersampled root-sum-of-squares magnitude, adjoint magnitude and backprojected residual magnitude. At volume boundaries we repeat the nearest slice. The model subtracts the center features from each of the five slices and applies a softmax across the five slice scores at each pixel. A convolution maps the weighted differences from 25 channels to 15. We add these to the central three slices’ features before applying the V5-initialized core.

We evaluate the V6 head on the original features and on horizontal, vertical and combined flips. We invert each transformation and average the aligned predictions. This final magnitude image receives no further complex data-consistency update. The 6× and 8× experiments below concern earlier models. Only the 4× experiment evaluates V6.

### Data and V2 backbone

We used the [Kaggle fastMRI knee multicoil collection](https://www.kaggle.com/datasets/arafatshovon/fastmri-knee-multicoil/data). We split by volume before sampling slices. Each mask retained a central calibration region spanning approximately 8% of columns. We sampled additional columns without replacement with exponentially decreasing probability away from the center. We normalized measurements and the root-sum-of-squares reference by the peak undersampled root-sum-of-squares magnitude. Coil maps came from normalized low-resolution calibration images.

Let A denote coil multiplication followed by the centered Fourier transform and masking, and y the measured data. Reconstruction starts from the adjoint b = Aᴴy. Each block constructs a guide by weighting unmeasured Fourier coefficients of the current estimate and transforming them back to image space. Attention uses log magnitude, sampling status and three radial bands. A convolutional network processes real and imaginary channels of the estimate and guide. It predicts a complex correction and log variance s. The correction is multiplied by sigmoid(−s − 5.5). Given the resulting proposal z, one conjugate-gradient step approximates the solution of (AᴴA + μI)x = b + μz with a learned positive μ per block.

Each epoch used four central-region slices per training volume, with two at 4× and one each at 6× and 8×. AdamW used a learning rate of 0.0002, cosine decay toward 0.00001 and weight decay of 0.0001 over 50 epochs with 624 updates per epoch. The objective combined magnitude absolute error, normalized squared error, squared relative measurement residual and an auxiliary Gaussian variance loss with weights 1, 0.1, 0.25 and 0.003. The variance loss used detached squared errors. We selected epoch 46 by minimizing NMSE + 0.06(1 − SSIM) + 0.12 Eₖ on 95 validation slices, where Eₖ = ‖Ax − y‖₂ / ‖y‖₂. We computed PSNR and structural similarity (SSIM) per slice using the reference peak. Normalized mean squared error (NMSE) divides squared magnitude error summed over pixels by the squared reference norm. Validation used slice offsets −4, −2, 0, 2 and 4 from the midpoint, paired respectively with accelerations of 4×, 6×, 4×, 8× and 4×.

## Retrospective evaluation

We evaluated offsets −3, 0 and 3 in each of 19 volumes with the same mask across methods for each slice and acceleration. The adjoint baseline used b directly. CG-SENSE used 12 conjugate-gradient iterations with a quadratic penalty of 0.01 and a zero prior. Both used the same estimated coil maps as UAF-Net. The table reports mean slice metrics. Each acceleration has 57 paired slices. The 513 method-level records represent repeated observations.

| Acceleration | Method | PSNR (dB) | SSIM | NMSE | Eₖ |
|---|---|---:|---:|---:|---:|
| 4 | adjoint | 28.11102 | 0.7316 | 0.03148 | 0.15944 |
| 4 | CG-SENSE | 28.55316 | 0.60724 | 0.03653 | 0.13615 |
| 4 | UAF | 32.46042 | 0.7809 | 0.01105 | 0.16577 |
| 6 | adjoint | 27.19492 | 0.68979 | 0.03689 | 0.11636 |
| 6 | CG-SENSE | 27.57465 | 0.57652 | 0.03915 | 0.09055 |
| 6 | UAF | 30.83061 | 0.74429 | 0.01517 | 0.12141 |
| 8 | adjoint | 26.7558 | 0.668 | 0.0399 | 0.08457 |
| 8 | CG-SENSE | 27.09054 | 0.57712 | 0.03911 | 0.06032 |
| 8 | UAF | 29.54794 | 0.7199 | 0.01999 | 0.09048 |

We averaged each method’s three slices within a volume before calculating paired differences. We resampled the 19 volume pairs with replacement 10,000 times at each rate and used the 2.5th and 97.5th percentiles of the mean differences. These exploratory intervals quantify variation across volumes in this split and omit variation across training seeds.

UAF-Net yielded higher PSNR than both comparators in every volume at all three rates. Relative to CG-SENSE, the mean gains were 3.91 dB at 4× (95% interval 2.98–4.80), 3.26 dB at 6× (2.52–4.00) and 2.46 dB at 8× (2.01–2.94). CG-SENSE achieved a lower measured residual in every paired volume. The mean increase in Eₖ for UAF-Net was approximately 0.03 at each rate.

![Paired image fidelity and measurement residual differences](results/ablation/paired.png)  
*Figure 1. Each point is the mean UAF-Net score minus the indicated comparator. Bars show 95% paired bootstrap intervals. Positive values favor UAF-Net on the left and the comparator on the right.*

The mean within-slice correlation of predicted standard deviation with absolute error was 0.057, 0.012 and −0.015 at 4×, 6× and 8×, respectively. Thus the internal variance estimates provided little information about where errors occurred.

## Validation studies

We compared two reduced networks with the full model at the same training budget. The full model has 27,220 trainable parameters. Removing frequency guidance leaves 25,264 parameters. Removing the variance head, gate and auxiliary objective together leaves 26,352 parameters. All three runs used the same volume split, sample order, masks and initial segment of the original cosine schedule.

We used the prespecified epoch-16 results for each model, irrespective of which epoch had the lowest validation score.

| Model at epoch 16 (9,984 updates) | PSNR (dB) | SSIM | NMSE | Eₖ |
|---|---:|---:|---:|---:|
| Full UAF-Net | 30.618 | 0.7306 | 0.01747 | 0.14550 |
| Without frequency guidance | 30.178 | 0.7180 | 0.01964 | 0.14667 |
| Without uncertainty branch | 30.465 | 0.7365 | 0.01836 | 0.14960 |

Compared with the full model, the model without frequency guidance had 0.440 dB lower PSNR and 0.0126 lower SSIM. The model without the uncertainty branch had 0.153 dB lower PSNR and 0.0059 higher SSIM. These single-seed comparisons also change parameter counts and initialization. They cannot isolate the effect of the gate alone.

![Validation trajectories of all three models](results/ablation/curves.png)  
*Figure 2. Mean validation metrics on the same 95 slices at each epoch. These trajectories describe optimization on one split.*

### Exploratory refinement

In a separate pilot we initialized from epoch 46, increased the residual weight to 0.55 and fine-tuned for 312 updates. A separate uncertainty estimator received detached reconstruction and residual features. Across the same 19 validation volumes, Eₖ fell from 0.14651 to 0.14291. PSNR fell from 31.034 to 30.975 dB. The paired volume bootstrap interval for the PSNR change was −0.088 to −0.033 dB. Mean correlation between estimated standard deviation and absolute error increased from 0.064 to 0.119 but remained weak. Additional training and the loss change are confounded.

## Full-volume validation at 4×

We tested whether a second learned reconstruction stage improved the frozen epoch-46 V2 prediction. We trained two refiners on the same 156 training volumes for 12 epochs with 156 updates per epoch. Both used a shared residual U-Net over eight stages, learned corrections to calibration-derived coil maps and three conjugate-gradient iterations per stage. The guided model added attention over unmeasured frequencies, a variance gate and an auxiliary variance loss. The control used the difference between the adjoint and current estimate as input instead. Both inherited the original V2 guidance. This comparison measures the combined effect of these refinement choices.

We used AdamW with a learning rate of 0.00005 and weight decay of 0.0001. The loss combined magnitude absolute error, a local SSIM penalty and a relative measurement loss. At epoch 3, continuation required a PSNR improvement of at least 0.10 dB over V2, an SSIM decrease no greater than 0.002 and a relative residual increase no greater than 5%. This decision used offsets −3, 0 and 3 from the same 19 validation volumes. Both refiners reached the 12-epoch limit (1,872 updates each).

We applied one retrospective 4× mask per volume, restored the original intensity scale of each slice and evaluated all 656 slices. We computed PSNR from each volume’s reference maximum and voxelwise mean squared error. SSIM used the volume peak as the data range for each slice, with scores averaged within volume. NMSE used the total squared error divided by total squared reference magnitude per volume. Each volume contributed equally to the following means.

| Model | Volume PSNR (dB) | SSIM | NMSE |
|---|---:|---:|---:|
| Frozen V2 | 35.561 | 0.8497 | 0.01392 |
| V4 guided | 36.991 | 0.8904 | 0.01054 |
| V4 control | 37.051 | 0.8935 | 0.01033 |

The guided refiner improved PSNR over V2 in all 19 volumes. The paired mean gain was 1.430 dB (95% bootstrap interval 1.260 to 1.580 dB). Against the control, it improved PSNR in 5 of 19 volumes and averaged −0.060 dB (−0.095 to −0.025 dB). The control had higher SSIM in every volume. Three guided reconstructions exceeded 40 dB, with a maximum of 40.47 dB. On the 57 pilot slices the relative measured residual increased from 0.1750 to 0.1845 with guided refinement. Full-volume measurement residuals were not recorded.

![PSNR per validation volume and guided versus control differences](results/v4/volume_pairs.png)  
*Figure 3. All 19 validation volumes at 4×. Positive bars favor the guided model. The volume identifiers follow the evaluation order.*

On identical V2 validation predictions, averaging slice PSNR within each volume and then averaging across volumes yielded 31.45 dB. The volume calculation yielded 35.56 dB. This 4.11 dB difference arises entirely from the metric definition. Neither figure should be compared directly with the retrospective three-slice experiment on different volumes.

## V5 adjacent-slice refinement at 4×

We froze the V2 and V4 control networks. A 2,861,401-parameter residual U-Net processed the central slice and two neighbors. Each slice contributed V4 and V2 magnitude, undersampled coil root-sum-of-squares magnitude, adjoint magnitude and backprojected residual magnitude. Pooled feature differences provided three spatial scales with learned channel weights. We used the existing coil maps and learned V4 corrections. V5 predicts a magnitude correction without a subsequent complex data-consistency step.

Training sampled a contiguous slab of up to 18 slices in each of 156 volumes, using interior slices as targets. The loss combined absolute error, normalized squared error, local structural dissimilarity and Fourier-domain error. We selected epoch 32 from 32 epochs by mean volume PSNR on the same 19 validation volumes used below. At volume boundaries we repeated the nearest available slice.

| Model | PSNR (dB) | SSIM | NMSE |
|---|---:|---:|---:|
| V2 | 35.561 | 0.8497 | 0.01392 |
| V4 guided | 36.991 | 0.8904 | 0.01054 |
| V4 control | 37.051 | 0.8935 | 0.01033 |
| V5 | 38.305 | 0.9118 | 0.00765 |

The mean V5 minus V4 control PSNR difference was +1.254 dB (paired bootstrap 95% interval +1.109 to +1.454). V5 improved PSNR in 19 of 19 volumes. 6 volumes reached 40 dB. These intervals omit checkpoint-selection uncertainty. The results describe validation performance on this subset and cannot establish performance on the PromptMR benchmark.

## V6 five-slice refinement

We initialized a five-slice model from V5 and added learned weights over differences between each slice and the center slice. A zero-initialized convolution preserved the original three-slice prediction before training. Training used a different retrospective 4× mask and up to 16 consecutive slices from each training volume. We excluded the outer two slices on each side of each slab from the targets and used a batch size of four. The V5 loss received an additional normalized squared error term with weight 0.5. The original core and new layers started at learning rates of 0.00003 and 0.0001, respectively. The V2 and V4 stages remained frozen.

Training stopped at epoch 17 after five epochs without improved validation PSNR. We selected epoch 12 and compared a single pass with the mean of four predictions after undoing horizontal and vertical flips. The predictions share one frozen front end. Both methods used the same 656 validation slices as V5.

| Model | PSNR (dB) | SSIM | NMSE |
|---|---:|---:|---:|
| V5 | 38.305 | 0.9118 | 0.00765 |
| V6 single pass | 38.356 | 0.9122 | 0.00758 |
| V6 flip average | 38.405 | 0.9127 | 0.00753 |

Single-pass V6 improved PSNR over V5 by 0.051 dB (paired 95% interval 0.034 to 0.069). Averaging the four orientations increased the gain to 0.100 dB (0.075 to 0.127). The flip average improved all 19 volumes. Six volumes reached 40 dB, the same count as V5. These validation estimates include checkpoint selection. Additional training, loss changes and wider slice context prevent attributing the entire gain to a single change.

![Validation history and volume-level gains](results/v6/training.png)  
*Figure 4. The left panel shows the 17 completed epochs. The right panel compares the selected V6 checkpoint with V5 using the same validation volumes.*

Flip dispersion correlated weakly with absolute error (mean within-volume correlation 0.281). An interval extending 1.96 flip standard deviations either side of the mean covered only 11.1% of reference intensities on average across volumes. This diagnostic shows that raw flip dispersion is unsuitable as a calibrated uncertainty interval.

V6 stores 3,962,202 parameters including the frozen stages. For one synthetic 15-coil input of 640 × 368 with 320 × 320 output, a single pass required approximately 1,031 GFLOPs in convolutional and linear layers, counting two operations per multiply-accumulate. This estimate excludes Fourier transforms, solver operations and elementwise arithmetic. The frozen front end accounts for 93% of the counted computation.

## Held-out evaluation

We chose 19 volumes from the [additional multicoil knee collection](https://www.kaggle.com/datasets/arafatshovon/knee-multicoil-val) by shuffling sorted paths with seed 20261229 and taking the first 19. Their filenames were disjoint from those in the original 194-volume dataset. This establishes file-level separation only. The collections come from the same data source, and subject identity was not independently verified. Models shared masks within each volume at each acceleration. We used retrospective variable-density sampling with 8% central calibration at every rate. The cohort contains 711 slices.

### Frozen 4× comparison

| Model | PSNR (dB) | SSIM | NMSE |
|---|---:|---:|---:|
| V4 control | 37.251 | 0.9077 | 0.00852 |
| V5 | 38.780 | 0.9276 | 0.00579 |
| V6 | 38.835 | 0.9280 | 0.00573 |
| V6 flip average | 38.894 | 0.9284 | 0.00566 |
| VarNet | 40.316 | 0.9401 | 0.00444 |

V6 minus V5 averaged +0.055 dB (paired 95% interval +0.036 to +0.074).

V6 flip average minus V5 averaged +0.114 dB (paired 95% interval +0.087 to +0.141).

V6 minus VarNet averaged -1.481 dB (paired 95% interval -1.900 to -1.082).

We used the [official pretrained fastMRI knee VarNet](https://github.com/facebookresearch/fastMRI/blob/main/fastmri_examples/varnet/run_pretrained_varnet_inference.py) with 12 cascades. Its original training distribution and possible overlap with this cohort limit attribution of any differences to architecture alone.

### Acceleration and neighboring-slice sensitivity

We applied the 4× V5 weights without retraining at higher accelerations. Repeating each central slice three times tests sensitivity to adjacent information at inference. It is not a separately trained single-slice model.

**4×**

| Model | PSNR (dB) | SSIM | NMSE |
|---|---:|---:|---:|
| V5 | 38.780 | 0.9276 | 0.00579 |
| V5 repeated center | 38.605 | 0.9264 | 0.00599 |
| VarNet | 40.316 | 0.9401 | 0.00444 |

**6×**

| Model | PSNR (dB) | SSIM | NMSE |
|---|---:|---:|---:|
| V5 | 36.060 | 0.8983 | 0.01054 |
| V5 repeated center | 36.014 | 0.8977 | 0.01067 |
| VarNet | 38.746 | 0.9247 | 0.00595 |

**8×**

| Model | PSNR (dB) | SSIM | NMSE |
|---|---:|---:|---:|
| V5 | 33.869 | 0.8635 | 0.01731 |
| V5 repeated center | 33.833 | 0.8627 | 0.01747 |
| VarNet | 37.525 | 0.9105 | 0.00754 |

At 4× on a Tesla T4, median inference time per slice was 1054.0 ms for V5 and 558.8 ms for pretrained VarNet. V6 timing was not measured. Timing used synchronized GPU forward calls, excluding disk access, input preprocessing and host transfers. The V5 refinement head used batches of up to four slices. Memory values are incremental peak allocations above the input and loaded model footprint.

Across held-out volumes, mean flip-dispersion correlation with absolute error was 0.341. The mean fraction of reference pixels within 1.96 standard deviations was 11.6%. Flip dispersion is an exploratory diagnostic, not a calibrated error distribution.

## Discussion and limitations

A better magnitude estimate can coincide with a larger complex measurement residual. Approximate sensitivity maps and limited solver iterations may contribute to this difference. The present experiments cannot separate those explanations. The reused evaluation split, central slice selection and single training seed limit generalization. The validation mixture assigns different slice offsets to different accelerations. Its aggregate scores cannot be compared directly with the retrospective 4× results. The V4 volume analysis reused validation data for continuation and cannot establish independent generalization. External evaluation, comparison with independently trained learned baselines and assessment of pathology preservation remain necessary before drawing clinical conclusions.

## Conclusion

At 4×, single-pass V6 improved mean volume PSNR by 0.055 dB over V5. Four-way averaging added 0.059 dB. The final estimate exceeded V5 on 18 of 19 held-out volumes and remained 1.422 dB below pretrained VarNet on average. Changes in training, loss and slice context limit attribution of the gain to attention alone. The magnitude results do not establish calibrated uncertainty or improved agreement with acquired measurements.

## Reproducibility

The [V6 checkpoint and metrics](https://www.kaggle.com/code/sivakarthick0801/uaf-v6-five-slice/output?scriptVersionId=390068889) were saved as a private Kaggle version.

The [V5 training run](https://www.kaggle.com/code/bharani25/uaf-v5) supplied the 32-epoch history, validation measurements and model weights. The separate recovery job is excluded.

The [paired V4 training run](https://www.kaggle.com/code/sivakarthick0801/uaf-v4-paired-pilot) and [full-volume validation](https://www.kaggle.com/code/sivakarthick0801/uaf-v4-volume-validation) used the same ordered validation split. We evaluated epoch 12 for both models.

The reported frequency-only endpoint came from the original interactive checkpoint. A fallback job resumed the same trajectory from update 8,736 and was excluded from all comparisons. The [frequency-only run](https://www.kaggle.com/code/sivakarthick0801/uaf-frequency-study/edit) used an interactive Kaggle session. The [uncertainty-only run](https://www.kaggle.com/code/sivakarthick0801/uaf-uncertainty-study) used a saved version. These private sessions require account access. The fixed seed was 42 for model initialization. The cohort split was by file, and patient-level independence was not established.

[Code and reproducibility materials](https://github.com/Siva05-code/uaf)
