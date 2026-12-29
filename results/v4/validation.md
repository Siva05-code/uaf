# V4 full-volume validation at 4×

Final epoch 12 on 656 slices across 19 reused validation volumes. The two refiners start from the same frozen V2 output.

|Model|PSNR (dB)|SSIM|NMSE|
|---|---:|---:|---:|
|V2|35.561|0.8497|0.01392|
|guided|36.991|0.8904|0.01054|
|control|37.051|0.8935|0.01033|

Guided minus V2 was +1.430 dB (paired bootstrap 95% interval +1.260 to +1.580).

Guided minus control was -0.060 dB (paired bootstrap 95% interval -0.095 to -0.025).

These results are exploratory. The pilot used three slices from these same volumes for continuation decisions. The baseline also inherits the original V2 guidance.
