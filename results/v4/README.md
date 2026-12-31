# UAF-Net V4 at 4× acceleration

Open docs/index.html from the archive root for the interactive comparison and docs/paper.html for the manuscript. The volume selector shows 19 validation volumes. The separate V2 section uses a different evaluation subset and scoring protocol.

## Reproduction

Install requirements.txt plus matplotlib and Markdown. Build the private Kaggle scripts with python -m kaggle_jobs.build_refiner volumes, python -m kaggle_jobs.build_refiner pilot and python -m kaggle_jobs.build_refiner validate. Each command writes job.py and submission metadata to a separate folder in .private. Set the Kaggle account in the metadata to your own before submitting. Run the pilot before validation and point the validation kernel source at the completed pilot. Attach the fastMRI multicoil knee dataset linked in KAGGLE.md. Training starts from outputs/v2/best.pt. Both refiners take frozen V2 predictions as input.

Store each downloaded job output under .private/volumes-output, .private/pilot-output and .private/validate-output, respectively. Run python -m analysis.analyze_refiner to check the volume records and calculate paired intervals. With the included aggregate results, run python -m reporting.report_refiner and python -m reporting.render_study to regenerate the dashboard and manuscript figures.

## Reading the results

The guided_epoch12.pt and control_epoch12.pt weights in outputs/v4 correspond to the final matched comparison. Initialize Refiner with guided=True or guided=False, respectively. The guided_best.pt file was selected by pilot slice PSNR. See evaluate_refiner.py for inference. The bootstrap used 10,000 paired draws over volumes with seed 42. The interactive and saved runs are repetitions of the same evaluation and must only be counted once.

The control corrects V2 using an adjoint residual and omits the extra frequency and uncertainty mechanisms. Both arms retain those mechanisms in frozen V2. This limits interpretation of the ablation. All results are retrospective research measurements without clinical validation.
