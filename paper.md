# UAF-Net for Multicoil Knee MRI Reconstruction with Five-Slice Attention

## Abstract

Adjacent knee MRI slices share anatomical structure, but the value of wider context can be difficult to separate from the effect of averaging multiple predictions. We developed UAF-Net, an uncertainty-aware, frequency-adaptive unrolled network for multicoil reconstruction at retrospective 4× acceleration. It combines physics-based updates, coil sensitivity refinement and five-slice attention. We trained on 156 volumes, selected the checkpoint using 19 validation volumes and compared frozen models on 19 additional volumes containing 711 slices.

The three-slice baseline achieved a mean volume peak signal-to-noise ratio (PSNR) of 38.780 dB. Five-slice UAF-Net reached 38.835 dB in a single pass. Averaging four orientations raised PSNR to 38.894 dB, with structural similarity of 0.9284 and normalized mean squared error of 0.005662. The mean paired gain over the baseline was 0.114 dB (95% bootstrap interval 0.087 to 0.141). Pretrained VarNet reached 40.316 dB on the same masks. Orientation averaging accounted for about half the observed gain over the baseline. The remaining difference includes changes in training and loss as well as slice context.

Keywords — Knee MRI, accelerated reconstruction, multicoil imaging, slice attention, test-time augmentation

## 1. Introduction

Undersampling reduces the number of phase-encoding lines available to reconstruct an image. Parallel imaging exploits coil sensitivity differences, while learned reconstruction methods also use structure learned from examples. The fastMRI collection provides multicoil measurements and reference images for examining these choices under controlled retrospective sampling [1].

A central slice presents a specific ambiguity. A weak edge may persist across adjacent slices, yet anatomy can also move or disappear through the stack. Treating every neighbor equally risks transferring an irrelevant boundary. We therefore use the center slice as the reference for learning spatially varying weights over neighboring features.

Our main question is how much the final estimator gains over an existing three-slice model. We compare both models on matched volumes, measure the additional gain from orientation averaging and examine whether disagreement between orientations identifies reconstruction errors.

The study extends our earlier single-coil diffusion and residual refinement work to multicoil knee measurements. Here we use a deterministic unrolled reconstruction and evaluate complete volumes. Differences in coil configuration, sampling and evaluation units preclude a direct numerical comparison with the earlier experiment.

## 2. Related work

### 2.1. Physics-based reconstruction

A multicoil acquisition provides several observations of the same object, each modulated by a different sensitivity field. An unrolled reconstruction uses these observations repeatedly during a fixed number of learned updates. In MoDL, a learned regularizer and a numerical solver alternate [2]. End-to-end VarNet learns sensitivity estimation as part of the reconstruction pipeline [3]. These choices influence where measurement information enters the network and which quantities can be evaluated after reconstruction.

### 2.2. Spatial attention and adjacent slices

HUMUS-Net integrates convolutional processing and transformer blocks at multiple spatial scales [4]. Through-plane context offers another source of information. TTMRI uses neighboring slices to transfer texture information into the target reconstruction [5]. The existence of these methods makes the distinction between attention within an image and weighting across slices important.

Table 1. Comparison of reconstruction strategies. Only VarNet was run as an external learned comparator in this study.

| Method | Main operation | Role in this study |
|---|---|---|
| MoDL [2] | Learned regularization and a consistency solver | Model-based precedent |
| VarNet [3] | Sensitivity estimation and cascaded updates | Pretrained comparator |
| HUMUS-Net [4] | Multiscale convolution and self-attention | Spatial context |
| TTMRI [5] | Texture transfer across slices | Through-plane context |
| UAF-Net | Weighted differences across five slices | Proposed estimator |

### 2.3. Research question

We study the additional information available after a physics-based network has reconstructed each slice. Our head combines differences between the center and its neighbors in a shared feature space. The network learns how much each offset contributes at each pixel. At inference, the same head can process reflected versions of the features without repeating the multicoil reconstruction.

We separate two comparisons. The first compares the three-slice and five-slice models after training. The second changes only the orientation averaging applied to a fixed checkpoint. This design isolates the effect of averaging but leaves several possible explanations for the difference between the trained models.

## 3. Methodology

### 3.1. Forward model

Let x denote the complex image and S(c) the sensitivity of coil c. The centered unitary Fourier transform F maps a coil image to k-space. A Cartesian mask M selects the sampled columns. For additive measurement error ε(c), the observation from each coil is

y(c) = M F(S(c) x) + ε(c)   (1)

Stacking the coil operators gives A. The adjoint reconstruction b = Aᴴy initializes the first learned stage. We estimate the initial sensitivity maps by normalizing low-resolution coil images formed from central calibration data.

### 3.2. System architecture

UAF-Net is a single network trained in stages. A physics-constrained backbone reconstructs a complex image. A sensitivity refiner corrects the coil maps and updates that image. A five-slice attention head then estimates the center-slice magnitude. The first two modules run once per slice. All four orientations share the same head weights.

![UAF-Net architecture](publication/figures/uaf-net-architecture.png)

Fig. 1. UAF-Net inference at 4×. The frozen stages run once per slice. Four orientations pass through the same five-slice head. The three-slice baseline is evaluated separately.

### 3.3. Physics-constrained updates

Each backbone stage weights unmeasured frequencies in three radial bands. A convolutional block predicts a complex correction and log variance s. Multiplying the correction by sigmoid(−s − 5.5) attenuates updates where predicted variance is high. For the resulting proposal z and learned positive weight μ, one conjugate-gradient iteration approximates the solution of

(AᴴA + μI)x = b + μz   (2)

The sensitivity refiner corrects and renormalizes the coil maps. Its eight stages use three solver iterations each and learn how much of the fitted update to retain.

### 3.4. Five-slice refinement

Each slice supplies five magnitude channels. These represent the refined estimate, backbone estimate, undersampled root-sum-of-squares image, adjoint image and backprojected measurement residual. We crop to the reference dimensions and normalize by a common input-derived peak across the volume. The target intensities are excluded from the feature stack.

For each center slice, let fⱼ denote the five-channel features at offset j, with j ranging from −2 to 2. We clamp out-of-range indices to the closest boundary slice. We compute differences dⱼ = fⱼ − f₀ and concatenate them into 25 channels. A 3 × 3 convolution with 32 outputs, a SiLU activation and a 1 × 1 convolution produce five scores at each pixel. A softmax over the slice axis gives weights αⱼ.

A second 3 × 3 convolution maps the concatenated weighted differences αⱼdⱼ to 15 channels. We add this tensor to the central three slices and pass the result through the residual U-Net. Zero initialization of the fusion convolution reproduces the three-slice input at the start of training. UAF-Net predicts a center-slice magnitude image. No further complex consistency step follows this prediction.

dⱼ = fⱼ − f₀,     αⱼ = exp(sⱼ) / Σₖ exp(sₖ)   (3)

Here sⱼ is the score for offset j. The sum extends over the five offsets at a fixed spatial location.

### 3.5. Training objective and optimization

We fixed the physics-based backbone at epoch 46 and the sensitivity refiner at epoch 12. The three-slice residual U-Net used three adjacent slices and learned channel weights across three spatial scales. We initialized the attention head’s residual core from the three-slice model at epoch 32. For each training volume we cached a contiguous slab of up to 16 slices, excluding two target locations at each end to preserve full context. We used batches of four, random in-plane flips and reversal of slice order.

With error e = prediction − target, the training loss combined mean absolute error, 0.9 times normalized squared error, 0.06 times structural dissimilarity and 0.05 times the mean magnitude of the orthonormal real Fourier transform of e. The three-slice baseline used a normalized error weight of 0.4. The training similarity term used 7 × 7 local windows.

AdamW used initial learning rates of 0.00003 for the inherited core and 0.0001 for attention and fusion, weight decay of 0.0001 and an 18-epoch cosine schedule. Validation PSNR peaked at epoch 12. Training stopped after epoch 17 following five epochs without improvement.

L = MAE + 0.9 NMSE + 0.06 (1 − SSIM) + 0.05 Lfreq   (4)

### 3.6. Final estimator

We apply the head to the original features, horizontal and vertical reflections and their combination. We undo each reflection and take the arithmetic mean of the four predictions. We retain the original orientation as the single-pass comparator.

x̂ = (1/4) Σᵣ Tᵣ⁻¹ h(Tᵣ f)   (5)

Here h is the trained magnitude head, f is the feature stack and Tᵣ denotes one of the four orientations.

### 3.7. Dataset and experimental protocol

We used two Kaggle distributions of fastMRI multicoil knee data [1, 6, 7]. The first supplied 156 training volumes, 19 validation volumes and 19 volumes used in earlier experiments. The final comparison used 19 volumes from the second collection, selected by shuffling sorted paths with seed 20261229. Their filenames were disjoint from the first collection. We could not establish patient-level independence.

At 4× we retained a central calibration band of approximately 8% of columns and sampled additional columns without replacement with exponentially decreasing weights away from the center. We used sampling seed 934000 plus the zero-based volume index. All methods shared the mask for each volume. The reference was the fully sampled root-sum-of-squares image.

Table 2. Volume allocation and use of reference data.

| Partition | Volumes | Purpose |
|---|---|---|
| Training | 156 | Fit the reconstruction stages |
| Validation | 19 | Select checkpoints on 656 slices for UAF-Net |
| Earlier evaluation | 19 | Separate exploratory experiments |
| Additional evaluation | 19 | Compare fixed models on 711 slices |

### 3.8. Evaluation metrics

For each volume, PSNR was 10 log₁₀ of the squared reference peak divided by the mean squared error across all voxels. NMSE was total squared error divided by total squared reference intensity. We averaged slice structural similarity (SSIM) using the volume peak as the data range. Every volume contributed equally to each reported mean.

PSNR = 10 log₁₀ (P² / MSE)   (6)

NMSE = ‖x̂ − t‖² / ‖t‖²   (7)

Here t is the reference and P its peak. Mean volume PSNR reached 38.894 dB, whereas averaging per-slice scores yielded 34.934 dB. The main comparison uses volume PSNR.

### 3.9. Statistical analysis

We resampled the 19 paired volumes with replacement 10,000 times using seed 2026. We report the 2.5th and 97.5th percentiles of the mean differences. These intervals describe variation across sampled volumes for fixed checkpoints.

We measured the population standard deviation across orientations and its Pearson correlation with absolute error within each volume. We also measured coverage within 1.96 standard deviations of the mean.

### 3.10. Implementation verification

We combined the selected weights into one checkpoint. On a separate 36-slice, 15-coil file, the unified CPU implementation reproduced every voxel of the original averaged reconstruction at 320 × 320 resolution. This check verifies software equivalence and contributes no additional observations to the held-out comparison.

## 4. Results and discussion

### 4.1. Training behavior

Validation PSNR increased from 38.283 dB after epoch 1 to 38.356 dB at epoch 12. At the selected checkpoint, averaging the four orientations increased validation PSNR to 38.405 dB. We retained epoch 12 for the held-out comparison.

![Validation results](publication/figures/uaf-net-validation.png)

Fig. 2. Validation trajectory and paired differences on the 19 development volumes. The held-out volumes did not determine checkpoint selection.

### 4.2. Quantitative comparison

Table 3. Frozen models at 4× on 19 held-out volumes. Higher PSNR and SSIM and lower NMSE indicate closer agreement with the reference.

| Model | PSNR (dB) | SSIM | NMSE |
|---|---|---|---|
| Refiner output | 37.251 | 0.9077 | 0.008523 |
| Three-slice baseline | 38.780 | 0.9276 | 0.005785 |
| UAF-Net single pass | 38.835 | 0.9280 | 0.005728 |
| UAF-Net four orientations | 38.894 | 0.9284 | 0.005662 |
| Pretrained VarNet | 40.316 | 0.9401 | 0.004442 |

### 4.3. Paired changes in PSNR

Table 4. Differences use unrounded volume measurements. A win means a positive difference.

| First model minus comparator | Mean (dB) | 95% interval (dB) | Wins |
|---|---|---|---|
| Single pass − baseline | +0.055 | +0.036 to +0.074 | 17/19 |
| Average − single pass | +0.059 | +0.048 to +0.070 | 19/19 |
| Average − baseline | +0.114 | +0.087 to +0.141 | 18/19 |
| Average − VarNet | -1.422 | -1.832 to -1.031 | 0/19 |

Averaging improved PSNR on every volume relative to single-pass UAF-Net. The final estimator exceeded the three-slice baseline on 18 volumes. VarNet had higher PSNR on all 19 volumes.

### 4.4. Contribution of neighboring slices

We replaced both neighbors in the trained three-slice baseline with copies of the center slice. Mean PSNR at 4× fell from 38.780 to 38.605 dB. Genuine neighboring slices improved the score on all 19 volumes by a mean of 0.175 dB (95% interval 0.144 to 0.209). Repeated inputs change the distribution seen during training. This comparison measures sensitivity to the inputs and cannot quantify the advantage over a separately trained single-slice model.

### 4.5. Disagreement across orientations

The mean within-volume correlation between flip dispersion and absolute error was 0.341. Only 11.6% of reference pixels fell within 1.96 flip standard deviations of the predicted mean. The orientations share a model and measurements. A shared error can persist in every orientation and yield little variation. These intervals therefore offer poor coverage as an uncertainty measure.

### 4.6. Acceleration and computational cost

At 6× and 8×, applying the frozen 4× three-slice weights yielded 36.060 and 33.869 dB, respectively. Pretrained VarNet yielded 38.746 and 37.525 dB. We evaluated UAF-Net only at 4×.

UAF-Net contained 3,962,202 parameters including frozen stages. The convolutional and linear operations in a single pass accounted for approximately 1,031 GFLOPs for a 15-coil input of 640 × 368 pixels. This estimate excludes Fourier transforms and solver operations. We did not measure end-to-end UAF-Net latency.

### 4.7. Interpretation and limitations

The improvement over the three-slice baseline came from two changes of similar magnitude. The single-pass change contributed 0.055 dB. Averaging four orientations added 0.059 dB. The second contrast holds the learned weights fixed. The first also changes the training samples, objective and optimization history. A matched retraining experiment would be needed to isolate the effect of five-slice attention.

The pretrained VarNet comparison provides a useful performance reference. Its training distribution and possible overlap with the evaluation cohort remain uncertain. The observed 1.422 dB advantage cannot be attributed solely to architecture. Both collections represent the same underlying data source, and a single training run leaves variation across initializations unmeasured.

Magnitude fidelity and agreement with acquired measurements address different questions. The final magnitude operation does not retain a unique phase, so a complex residual for the final output would require additional assumptions. No reader study assessed diagnostic accuracy or preservation of pathology.

## 5. Conclusion

In summary, four-orientation UAF-Net yielded a small, consistent improvement over the three-slice baseline at 4×. The clearest reproducible effect was the incremental benefit of averaging the same model across orientations. Independent cohorts and matched training controls remain priorities for evaluating generalization.

## Code and data availability

The implementation, model inventory and coded volume results are available at https://github.com/Siva05-code/uaf/tree/9a9aeb6. Source data are available through the listed collections subject to their access terms. Individual scan images are excluded from this public copy.

## References

[1]  Zbontar J et al. fastMRI: An Open Dataset and Benchmarks for Accelerated MRI. 2018. https://arxiv.org/abs/1811.08839

[2]  Aggarwal HK, Mani MP, Jacob M. MoDL: Model Based Deep Learning Architecture for Inverse Problems. 2017. https://arxiv.org/abs/1712.02862

[3]  Sriram A et al. End-to-End Variational Networks for Accelerated MRI Reconstruction. 2020. https://arxiv.org/abs/2004.06688

[4]  Fabian Z, Tinaz B, Soltanolkotabi M. HUMUS-Net: Hybrid unrolled multi-scale network architecture for accelerated MRI reconstruction. 2022. https://arxiv.org/abs/2203.08213

[5]  TTMRI: Multislice texture transformer network for undersampled MRI reconstruction. IET Image Processing. https://doi.org/10.1049/ipr2.13089

[6]  Kaggle. fastMRI Knee Multicoil. https://www.kaggle.com/datasets/arafatshovon/fastmri-knee-multicoil

[7]  Kaggle. Knee Multicoil Val. https://www.kaggle.com/datasets/arafatshovon/knee-multicoil-val
