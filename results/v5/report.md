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
