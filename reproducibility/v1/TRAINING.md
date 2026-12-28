# Tuned UAF-Net for fastMRI multicoil knee reconstruction

Open outputs/v1/UAF_Results.html for the reserved-volume results and outputs/v1/tuned_gpu_output/report.html for training and validation. Keep the archive private because it contains dataset-derived images. No raw HDF5 volumes are bundled.

## Run and checkpoint

The selected model is outputs/v1/tuned_gpu_output/best.pt. Kaggle ran train_uaf.py in an interactive T4 GPU draft using a single CUDA device. The run finished eight epochs in about 903 seconds including validation and final predictions. The separate queued duplicate was stopped. The saved weights, history and prediction arrays were downloaded from the interactive session. The shorter CPU training job is a separate preliminary experiment.

A seeded filename split assigned 156 volumes to training, 19 to validation and 19 to the held-out experiment. Each epoch used one slice per training volume. The eight offsets were 0, −2, +2, −4, +4, −1, +1 and −3 from center. This gives 1,248 updates. The selected epoch 5 weights reflect 780 updates. Masks sampled nominal 4×, 6× and 8× in a 2:1:1 schedule with an 8% central band. All images used the same scale as their measured data. The loader checked full RSS agreement before masking.

The network uses four independent complex residual stages with frequency attention, a log variance head and one conjugate gradient step per stage. We zero-initialized the correction outputs and shifted initial log variance from −4 to −6.5. Four calibration slices favored initial μ = 0.5 among 0.05, 0.5, 2 and 8 with zero residuals. Learned μ values were about 0.430, 0.426, 0.425 and 0.457. Only the initial μ was swept. Other settings are engineering choices. The comparison with the earlier pilot changes multiple variables at once and cannot isolate their contributions.

Training used AdamW with initial learning rate 0.0005, cosine decay toward 0.00003 over ten scheduled epochs, weight decay 0.0001, batch size one and gradient norm clipping at 1. Loss combines magnitude L1, 0.1 times NMSE, 0.08 times squared relative measured error and 0.003 times stage-averaged variance likelihood with detached residuals. Selection minimized NMSE + 0.06 × (1 − SSIM) + 0.12 × Ek over eight fixed 4× validation slices. Three epochs without improvement triggered early stopping. The other 11 validation slices were excluded from checkpoint selection.

## Reproduce

Attach arafatshovon/fastmri-knee-multicoil in Kaggle and run reproducibility/v1/train_uaf.py with GPU acceleration. The CPU branch runs a shorter experiment by design. Exact GPU values can vary. The private outputs/v1/frozen_run/frozen.py script embeds the selected weights and checks the expected manifest and weight digest before scoring. Its use requires the same Kaggle dataset mount. Rebuilding it with prepare_evaluation.py requires the archived checkpoint and volume manifest.

For local retrospective reconstruction, install torch, h5py, numpy, scikit-image and Pillow. Use a fully sampled multicoil file with reconstruction_rss. The command generates a prediction PNG and NPZ plus metrics.

    python reconstruct.py file.h5 outputs/v1/tuned_gpu_output/best.pt --R 4 --offset 0 --out prediction

Run the following from the extracted archive root to regenerate the local reports.

    python reproducibility/v1/score_training.py outputs/v1/tuned_gpu_output
    python reproducibility/v1/heldout_report.py

## Interpretation

The file split does not establish subject independence. The three test slices per volume do not represent entire scans. Nominal acceleration is calculated on stored width. The model uses simple ACS sensitivity estimates, so measured consistency can differ from image fidelity. Ek is computed on the full complex grid. PSNR and SSIM use each reference peak on the cropped magnitude. Comparisons with Phase 1 single-coil metrics or published benchmark scores are inappropriate. The uncertainty output is experimental. This research prototype has no clinical validation.
