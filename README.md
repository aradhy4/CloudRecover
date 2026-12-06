# CloudRecover: Uncertainty-Aware Reconstruction of Cloud-Obscured Satellite Imagery

## 1. Abstract

Clouds cover a large share of optical satellite images and make the affected pixels unusable. CloudRecover
reconstructs the obscured surface from a single cloudy image and, unlike a plain reconstruction network, also says
**where its reconstruction can be trusted**. A cloud-segmentation U-Net estimates a per-pixel cloud probability;
a residual reconstruction U-Net produces an initial estimate whose per-pixel uncertainty is measured with Monte
Carlo (MC) Dropout; the estimate is blended into the input only where cloud is likely (so clear pixels are
preserved); the uncertainty is calibrated on validation data and turned into high / medium / low reliability maps.
A second, uncertainty-guided refinement U-Net was built and evaluated as well. It did **not** improve validation
error, so the deployed configuration (chosen on validation, before testing) stops after the soft blend, and the
refinement stage is reported as a negative ablation result with its diagnosed cause.
All networks are trained from scratch on RICE-I, RICE-II and SEN12MS-CR and evaluated on unseen scenes against
identity, Random Forest, XGBoost, a convolutional autoencoder and a plain U-Net, with an ablation of every
component.

The components are established techniques (U-Net, MC Dropout, soft mask blending, residual refinement, isotonic
recalibration). The contribution of this project is their combination into one leakage-safe pipeline and a careful,
reproducible evaluation, not a new method.

## 2. Problem statement

Given a cloudy optical image *x* (and, for RICE-II, no mask at test time), estimate the cloud-free image *y* of
the same area, such that (i) pixels that were already clear are not degraded, (ii) cloud-covered pixels are
reconstructed as accurately as possible, and (iii) every output pixel carries a calibrated estimate of its own
reliability. Reconstruction under thick cloud is fundamentally under-determined from a single optical image, so
(iii) is as important as (ii).

## 3. Motivation

Downstream users (land-cover mapping, vegetation monitoring, change detection) cannot tell a hallucinated
reconstruction from an observed one. A reconstruction that is visually plausible but wrong is worse than a gap.
Reliability maps let a user keep high-reliability pixels and mask the rest.

## 4. Objectives

1. Detect clouds and reconstruct cloud-covered pixels while preserving clear pixels.
2. Quantify per-pixel uncertainty (MC Dropout, T = 5 / 10 / 20 / 30 passes) and evaluate whether it ranks errors.
3. Use uncertainty to guide a refinement stage, and recompute uncertainty afterwards.
4. Calibrate uncertainty on validation data only and produce reliability maps.
5. Compare against classical and deep baselines; ablate every component; test robustness and generalisation.
6. Provide a GUI, notebooks, tests and documentation that only show measured results.

## 5. Datasets

| Dataset | Content | Use here |
|---|---|---|
| **RICE-I** (Lin et al., 2019) | 500 cloudy / clear RGB pairs, 512 × 512, thin haze, no masks | Reconstruction (haze) |
| **RICE-II** (Lin et al., 2019) | 736 cloudy / clear / mask triplets, 512 × 512, thin and thick cloud | Reconstruction, segmentation, full pipeline |
| **SEN12MS-CR** (Ebel et al., 2021) | Sentinel-2 13-band cloudy / clear pairs, 256 × 256, four seasons | Reconstruction, multispectral input, NDVI |

The SEN12MS-CR archive available for this project (`Data.zip`, 15.4 GB) contains Sentinel-2 data only. The
Sentinel-1 SAR part (55.4 GB) did not fit on the disk, so **no SAR is used anywhere**. SAR is never simulated or
replaced by random values. The SAR-assisted experiment is replaced by an auxiliary-band experiment (Section 16) and
labelled as such. SEN12MS-CR has no cloud masks; its "changed-pixel fraction" is used only as a proxy.

## 6. Research-integrity constraints

- Only RICE-I, RICE-II and SEN12MS-CR. No synthetic clouds, no synthetic datasets, no extra downloads.
- No pretrained weights: every network is initialised randomly and trained from scratch.
- No test data in training, early stopping, threshold selection or calibration. Splits are by **scene group**.
- Original dataset files are never modified. SEN12MS-CR is read directly from the zip; RICE patches are cut on the fly.
- No hard-coded predictions or metrics. Every number in this README, the GUI and the notebooks is read from files
  written by the experiment scripts, and `scripts/verify_reconstructions.py` re-computes the metrics from the saved
  images.
- Smoke-test runs (2 epochs) only check the code and are never reported as results.

## 7. Preprocessing

```mermaid
flowchart LR
    A[Raw RICE-I / RICE-II PNG<br/>SEN12MS-CR GeoTIFF in zip] --> B[Integrity checks<br/>size, channels, NaN, pairing]
    B --> C[Exact + perceptual<br/>duplicate detection]
    C --> D[Alignment check<br/>phase correlation]
    D --> E[Scene grouping<br/>adjacent crops share borders]
    E --> F[Group-level split 70/15/15<br/>balanced coverage, terrain, season]
    F --> G[(manifests + split CSVs)]
    G --> H[On-the-fly patches<br/>train: random 256 crop + flips/rot90<br/>val/test: 4 fixed 256 tiles]
```

- RICE: uint8 / 255 → [0, 1]. SEN12MS-CR: DN clipped to [0, 10000] / 10000 (reflectance); RGB = B4, B3, B2, NIR = B8.
- RICE-II masks: any channel > 127 is cloud; white = thick, blue / yellow = thin.
- RICE consecutive ids are adjacent crops of the same scene, so images are grouped into scenes before splitting
  (RICE-I 44 groups, RICE-II 18 groups); near-duplicate groups stay together.
- SEN12MS-CR: 194 misaligned pairs excluded (alignment measured on unchanged pixels); 448 stray duplicate files ignored.
- Augmentation (flips, 90° rotations, random crops) is applied to training data only.

Details: [docs/preprocessing_report.md](docs/preprocessing_report.md), [docs/preprocessing_report_sen12mscr.md](docs/preprocessing_report_sen12mscr.md).

## 8. Exploratory data analysis

23 plots in `results/eda/`, written up in [docs/eda_observations.md](docs/eda_observations.md). Key findings that
shaped the method:

- Cloud **coverage is not optical thickness** (near-zero rank correlation between coverage and cloud-pixel
  brightness change), so they are analysed separately.
- RICE-II clear references were acquired at a different time: even mask-confirmed clear pixels differ between input
  and reference. This sets an error floor that no method can remove and explains why copying clear pixels does not
  give zero error.
- Haze (RICE-I) lowers contrast, thick cloud (RICE-II) raises it; the two datasets need separate models.

## 9. System architecture

```mermaid
flowchart TB
    X[Cloudy image x] --> S[Segmentation U-Net<br/>BCE + Dice]
    X --> R[Reconstruction U-Net<br/>residual output, Dropout2d]
    S --> P[cloud probability p]
    R -->|T MC Dropout passes| MU[mean mu, std s1]
    P --> B1["init = p·mu + (1-p)·x"]
    MU --> B1
    X --> B1
    B1 --> RF[Refinement U-Net<br/>input: init, x, p, s1]
    P --> RF
    MU --> RF
    X --> RF
    RF -->|T MC passes| S2[refined, std s2]
    S2 --> B2["final = p·refined + (1-p)·x"]
    P --> B2
    S2 --> U["final std = p·sqrt(s2² + (p·s1)²)"]
    U --> C[Validation-fitted calibration<br/>scale s, isotonic error model]
    C --> REL[Reliability map<br/>high / medium / low]
```

The diagram shows the full two-stage design (ablation row G). Which configuration is deployed is chosen on
**validation** MAE among C (stop after `init`, final std = p·s1), D and G, by `scripts/evaluate_pipeline.py`, and is
stored in `results/ablation/<profile>/reliability_calibration.json`. On the standard run the choice is **C**: the
refinement branch is evaluated but not deployed (Section 14).

One inference function (`src/inference/reconstruct.py`) and one pipeline class (`src/refinement/pipeline.py`,
`CloudRecover.run`) are used by the evaluation scripts, the verification script and the GUI.

## 10. Classical baselines

Random Forest (Breiman, 2001) and XGBoost (Chen & Guestrin, 2016) regress the per-pixel residual
(clear − cloudy) from 26 features of the cloudy image only: RGB, luminance, channel max / min, saturation, a
15 px dark channel (He et al., 2009), local luminance means and standard deviations at several window sizes, 31 px
colour means, gradient magnitude, Laplacian, pixel position and tile-level statistics. A zero prediction reproduces
the input. The masks are used only to balance cloud / clear samples during training. `scripts/train_ml_baselines.py`, `configs/ml_standard.yaml`.

## 11. Deep reconstruction models

- **Convolutional autoencoder**: encoder-decoder without skip connections, sigmoid output.
- **U-Net** (Ronneberger et al., 2015), built from scratch: depth 4, channels 32-64-128-256, bottleneck 512,
  BatchNorm, Dropout2d (p = 0.1) in the bottleneck and decoder. The output is **residual**
  (input + learned correction, zero-initialised head, as the long skip in DSen2-CR, Meraner et al., 2020), so the
  untrained network is the identity mapping instead of a flat grey image.
- Loss: L1 + 0.2 · (1 − SSIM) + 1.0 · L1 inside the cloud mask (RICE-II only). L1 + SSIM follows Zhao et al. (2017);
  the cloud term focuses capacity on obscured pixels. Losses are computed in fp32 even under mixed precision
  (an fp16 SSIM diverged in an early run).

## 12. Cloud segmentation

U-Net with the same backbone and one logit output, trained on RICE-II masks with BCE + Dice (Milletari et al.,
2016), monitored by validation IoU. The decision threshold is chosen on validation (max F1) and applied unchanged
to test. Metrics: IoU, Dice, precision, recall, F1, accuracy, ROC-AUC, PR / average precision, confusion matrix,
thin- and thick-cloud recall, metrics per coverage bin. The pipeline uses the **soft probability**, not the
thresholded mask.

## 13. MC Dropout uncertainty

At inference, BatchNorm stays in eval mode while the Dropout2d layers are kept active (Gal & Ghahramani, 2016);
T stochastic passes give a per-pixel mean and standard deviation (computed with shifted sums for numerical
stability). T = 5, 10, 20, 30 are compared (nested samples from 30 passes). Quality is measured by Spearman /
Pearson correlation between std and |error|, sparsification curves and AUSE / AURG (Ilg et al., 2018),
risk-coverage curves (Geifman & El-Yaniv, 2017), reliability diagrams and uncertainty calibration error, and
Gaussian interval coverage at 50 / 80 / 90 / 95 %. The recommended T is the smallest T whose validation AUSE is
within 5 % of the best. MC Dropout captures model (epistemic) uncertainty only.

## 14. Uncertainty-guided refinement

A second residual U-Net receives `[init, x, p, u]` (u = mean-channel MC std, scaled by a constant fitted on the
training predictions) and outputs a corrected reconstruction, which is blended again with p. Its loss is applied to
the final blended output. **Leakage safety:** the refiner must learn from stage-1 errors that look like test errors,
so its training inputs come from **out-of-fold** stage-1 models: the RICE-II training scenes are split into 3 group
folds and each fold is predicted by reconstruction and segmentation models trained on the other two. Validation and
test images are predicted by the main models. After refinement, MC Dropout over the refiner gives s2 and the final
uncertainty is `p · sqrt(s2² + (p · s1)²)` (independence assumption).

**Outcome (negative result).** On validation, refinement made the blended estimate worse (MAE 0.0431 without
refinement, 0.0513 with the no-uncertainty refiner, 0.0549 with the uncertainty-guided one), so it is not part of the
deployed configuration. The diagnosed cause is a train / test input mismatch inherent to the out-of-fold design on a
small dataset. With only 10 RICE-II training scene groups, each fold model must generalise to unseen scenes, and
the out-of-fold stage-1 estimates are much weaker than the main models' estimates. The initial-estimate MAE is 0.063
on train (out-of-fold) vs 0.043 on validation, and the mask IoU is 0.42 vs 0.53. So the refiner learns large
corrections that overshoot on the better inputs it sees at validation and test time. The correction is residual
and starts at zero, so the degradation is learned; it is not an initialisation artefact.

## 15. Reliability assessment

On **validation** pixels only, two maps are fitted: a variance scale s (maximum-likelihood Gaussian scale,
Laves et al., 2020) for interval coverage, and an isotonic regression from σ to expected |error|
(cf. Kuleshov et al., 2018). Each test pixel is labelled **high** reliability if its expected error is ≤ 0.03
(about 8 grey levels), **low** if > 0.08 (about 20 grey levels), otherwise medium. The thresholds were fixed before
looking at test results. The evaluation reports the share of pixels in each class and the error actually observed
in each class.

## 16. Auxiliary-input fusion (SAR substitute)

The original design compares an optical-only model with a SAR-assisted one. Without Sentinel-1 data, the same
design is run with the **other Sentinel-2 bands as the auxiliary input**: RGB → RGB (optical-only),
RGB + NIR → RGB + NIR, and all 13 bands → RGB + NIR. This tests whether extra, partly cloud-penetrating bands
(NIR, SWIR) help; it does **not** test SAR, and no conclusion about SAR is drawn.

## 17. Training procedure

AdamW (Loshchilov & Hutter, 2019), linear warm-up then cosine decay (floor 2 % of the base rate), gradient
clipping at 1.0, mixed precision with a gradient scaler, early stopping on the validation metric (patience 25,
maximum 100 epochs), best and latest checkpoints with the full RNG state (resume is exact; tested), seed 42.
Settings are in `configs/*_standard.yaml`; `*_smoke.yaml` are 2-epoch code tests and `recon_full.yaml` is a longer
schedule. Weight EMA was implemented and disabled because averaged BatchNorm statistics did not match the averaged
weights.

## 18. Evaluation protocol and metrics

- Test splits are unseen scene groups. Every image is evaluated as four fixed 256 px tiles (RICE) or the full
  256 px patch (SEN12MS-CR); the pipeline evaluation runs on full 512 px images and scores the same tiles.
- Reconstruction: MAE, MSE, RMSE, PSNR, SSIM (Gaussian window, Wang et al., 2004) and R² for the whole image, cloud
  pixels and clear pixels (true RICE-II mask). Per-tile means are reported, with pooled R² over all pixels (per-tile
  R² is unstable on flat tiles).
- Segmentation, uncertainty and reliability metrics as described above; costs: parameters, checkpoint size,
  training time, inference time and refinement overhead.
- `scripts/verify_reconstructions.py` re-computes every model's metrics from its saved outputs through the shared
  inference function, checks that PNG exports are lossless and compares tile metrics with full-image metrics.

## 19. Results

<!-- RESULTS:START -->
*Generated from `results/` by `scripts/write_final_report.py` (profile `standard`); full tables in [docs/results_standard_final.md](docs/results_standard_final.md).*

**Whole-image test metrics (per-tile means; pooled R²)**

| dataset | model | images | mae | rmse | psnr | ssim | pooled_r2 |
|---|---|---|---|---|---|---|---|
| RICE1 | unet | 288 | 0.0347 | 0.0417 | 28.5969 | 0.9349 | 0.9302 |
| RICE1 | random_forest | 288 | 0.0477 | 0.0544 | 27.2877 | 0.9016 | 0.8679 |
| RICE1 | xgboost | 288 | 0.0494 | 0.0574 | 25.7985 | 0.8965 | 0.8734 |
| RICE1 | autoencoder | 288 | 0.0567 | 0.0722 | 23.5190 | 0.6150 | 0.8386 |
| RICE1 | identity | 288 | 0.1257 | 0.1390 | 17.7716 | 0.7660 | 0.4213 |
| RICE2 | unet | 424 | 0.0504 | 0.0606 | 25.8332 | 0.8397 | 0.8824 |
| RICE2 | xgboost | 424 | 0.0611 | 0.0701 | 24.9364 | 0.7922 | 0.8420 |
| RICE2 | random_forest | 424 | 0.0641 | 0.0736 | 24.7683 | 0.7960 | 0.8180 |
| RICE2 | identity | 424 | 0.0715 | 0.0995 | 24.0326 | 0.7582 | 0.5766 |
| RICE2 | autoencoder | 424 | 0.0790 | 0.0976 | 22.2476 | 0.8077 | 0.6686 |
| SEN12MSCR | unet_in13_out4 | 1186 | 0.0207 | 0.0268 | 32.5322 | 0.9042 | 0.4176 |
| SEN12MSCR | unet | 1186 | 0.0208 | 0.0267 | 32.4302 | 0.9136 | 0.4406 |
| SEN12MSCR | random_forest | 1186 | 0.0234 | 0.0297 | 31.6887 | 0.8802 | 0.2489 |
| SEN12MSCR | xgboost | 1186 | 0.0243 | 0.0305 | 31.7204 | 0.8833 | -0.0420 |
| SEN12MSCR | identity | 1186 | 0.1198 | 0.1506 | 20.5665 | 0.7107 | -25.7589 |

**Cloud segmentation (RICE-II test, threshold chosen on validation)**

| threshold (val) | IoU | Dice | precision | recall | accuracy | ROC-AUC | AP | thin recall | thick recall |
|---|---|---|---|---|---|---|---|---|---|
| 0.482 | 0.642 | 0.782 | 0.784 | 0.780 | 0.843 | 0.911 | 0.893 | 0.438 | 0.956 |

**CloudRecover ablation (RICE-II test)**

The final configuration is chosen by validation MAE among C, D and G (C: 0.0431, D: 0.0513, G: 0.0549), giving row **C**. The test split was not used for this choice.

| row | description | MAE clear | MAE cloud | MAE whole | PSNR | SSIM |
|---|---|---|---|---|---|---|
| identity | identity (input) | 0.0239 | 0.1266 | 0.0715 | 24.0326 | 0.7582 |
| A | U-Net | 0.0385 | 0.0605 | 0.0504 | 25.8955 | 0.8399 |
| B | + soft mask guidance | 0.0225 | 0.0591 | 0.0393 | 28.0561 | 0.8463 |
| C | + MC Dropout mean | 0.0224 | 0.0593 | 0.0393 | 28.0368 | 0.8460 |
| D | + refinement (no uncertainty input) | 0.0222 | 0.0714 | 0.0452 | 26.8646 | 0.8183 |
| E | + uncertainty-guided refinement, no final blend | 0.1785 | 0.1388 | 0.1653 | 15.9037 | 0.4034 |
| G | + uncertainty-guided refinement + final blend | 0.0298 | 0.0805 | 0.0536 | 25.6802 | 0.8094 |
| final | CloudRecover final (configuration selected on validation) | 0.0224 | 0.0593 | 0.0393 | 28.0368 | 0.8460 |
| oracle | U-Net + true-mask blend (upper bound) | 0.0239 | 0.0605 | 0.0390 | 28.1583 | 0.8297 |

**Reliability classes (test pixels; calibrated on validation)**

| reliability | pixel_share | mean_abs_error | share_in_true_cloud |
|---|---|---|---|
| high | 0.2499 | 0.0150 | 0.0562 |
| medium | 0.7284 | 0.0464 | 0.4447 |
| low | 0.0218 | 0.0788 | 0.9996 |

**SEN12MS-CR: optical-only vs auxiliary multispectral input (SAR substitute)**

| input_output | model | mae | psnr | ssim |
|---|---|---|---|---|
| identity (input) | identity | 0.1198 | 20.5665 | 0.7107 |
| RGB -> RGB | unet_SEN12MSCR | 0.0208 | 32.4302 | 0.9136 |
| 13 bands -> RGB+NIR | unet_SEN12MSCR_in13_out4 | 0.0207 | 32.5322 | 0.9042 |

<!-- RESULTS:END -->

## 20. Ablation study

| Row | Configuration |
|---|---|
| A | U-Net (deterministic) |
| B | A + soft mask guidance with the predicted cloud probability |
| C | B with the MC Dropout mean instead of the deterministic output |
| D | C + refinement **without** the uncertainty input, final blend |
| E | C + refinement **with** the uncertainty input, no final blend |
| F | auxiliary-input fusion (SEN12MS-CR multispectral; Section 16; SAR not available) |
| G | C + uncertainty-guided refinement + final blend (full two-stage design) |
| final | deployed CloudRecover: the row among C, D, G with the lowest **validation** MAE (C on the standard run), with calibrated uncertainty and reliability maps |
| oracle | A blended with the **true** mask: an upper bound for mask guidance, not deployable |

Results: `results/ablation/standard/`, [docs/results_standard_final.md](docs/results_standard_final.md).

## 21. Robustness and generalisation

`scripts/analyze_robustness.py`: MAE by tile cloud coverage, thin vs thick cloud (mask classes), terrain,
SEN12MS-CR season and changed-pixel fraction, cross-dataset model swaps (RICE-I model on RICE-II and vice versa)
and small radiometric perturbations of the test input (Gaussian noise, gain). The perturbation test is a
sensitivity check; no clouds are synthesised and the references are unchanged. All test scenes are unseen by
construction.

## 22. NDVI analysis

NDVI = (B8 − B4) / (B8 + B4) (Rouse et al., 1974) is computed from the reconstructed and the clear SEN12MS-CR
reflectance, per tile, per season and per changed-pixel bin, for the RGB+NIR and 13-band models
(`scripts/analyze_ndvi.py`). RICE has no NIR band, so no NDVI is computed there.

## 23. Graphical interface

```bash
.venv/Scripts/streamlit run gui/app.py         # presentation app (one screen)
.venv/Scripts/streamlit run gui/app_full.py    # detailed results browser (7 pages)
```

`gui/app.py`: choose a model (thick clouds: CloudRecover trained on RICE-II; thin haze: U-Net trained on RICE-I),
click one of 12 built-in test images (scenes never seen in training) or upload an image. The default gallery
shows **selected examples** (`scripts/select_showcase.py`: every test image is scored, shortlisted at >= 40% less
error, then picked for clear and varied scenes); a toggle switches to an evenly spaced gallery that is not
chosen by score, and the whole-test-set improvement rate is displayed next to it. It shows the reconstruction, the detected clouds,
the per-pixel reliability map and, when a clear reference exists, PSNR / SSIM / MAE of the input and the output,
computed live. An upload without a reference gets no score.

`gui/app_full.py`: Dashboard, Cloud Reconstruction, Dataset Explorer, EDA Dashboard, Model Performance,
Uncertainty Analysis, Ablation. Missing checkpoints or result files are reported, never replaced by placeholder numbers.

## 24. Reproducing the results

```bash
pip install -r requirements.txt        # CUDA build of torch first on NVIDIA machines
python scripts/inspect_datasets.py; python scripts/prepare_data.py; python scripts/prepare_sen12mscr.py
python scripts/run_eda.py; python scripts/run_eda_sen12mscr.py
python scripts/train_ml_baselines.py --config configs/ml_standard.yaml
bash scripts/run_phase6_standard.sh                      # U-Net + autoencoder, 3 datasets
bash scripts/run_remaining.sh                            # segmentation, multispectral fusion, folds, MC Dropout,
                                                         # stage 1, refinement, pipeline eval, robustness, NDVI,
                                                         # verification, report, notebooks, tests (sequential)
```

Data paths are in `configs/default.yaml`. Every training script accepts `--resume`.

```
configs/        experiment settings (smoke / standard / full)
src/data        dataset readers, manifests, PyTorch datasets
src/preprocessing  cleaning, duplicates, grouping, splitting, patches, augmentation
src/models      U-Net, autoencoder, pixel features for the classical baselines
src/training    losses, trainer (AMP, early stopping, exact resume)
src/inference   shared reconstruction function
src/uncertainty MC Dropout, uncertainty metrics, calibration, reliability
src/refinement  CloudRecover pipeline and refinement dataset
src/evaluation  reconstruction and segmentation metrics
scripts/        every experiment, analysis and report
gui/app.py      Streamlit interface
notebooks/      01-07, built and executed by scripts/build_notebooks.py
tests/          unit and regression tests
docs/           reports generated from results
```

## 25. Limitations and future work

- **No SAR.** The SAR-assisted components could not be run with the available data; the multispectral substitute
  does not answer the SAR question.
- **Few independent scenes.** RICE-II has only 18 scene groups (4 in test), so test results carry substantial
  scene-level variance, and a train / test brightness shift remains despite balancing.
- **Temporal-difference floor.** Clear references are later acquisitions; part of the measured error is real
  surface change, not reconstruction error.
- **Regression to the mean under thick cloud.** With pixel losses and no information below thick cloud, the
  networks predict smooth, plausible surfaces; fine structure under thick cloud is not recoverable from one
  optical image. The reliability map is designed to flag exactly these pixels.
- **Epistemic only, and too small.** MC Dropout (p = 0.1) does not model aleatoric noise, and its raw spread is far
  smaller than the actual error: the Gaussian scale fitted on validation is in the hundreds. The interval scale
  and the isotonic error model (both fitted on validation) correct the magnitude. Only the *ranking* of pixels by
  uncertainty comes from MC Dropout itself, and that ranking is what the sparsification metrics measure.
- **Colour hallucination under thick cloud over water.** Where thick cloud hides open ocean completely, the
  RICE-II model sometimes fills the gap with green, land-like texture (e.g. test images RICE2_43, RICE2_50). The error
  numbers still improve because white cloud is removed, but the colour is visibly wrong; the reliability map marks
  these regions medium or low.
- **Intervals over-cover.** Clear pixels get near-zero predicted std (p ≈ 0) but still differ from the reference by
  about 0.02 through real surface change, so the single Gaussian scale fitted on validation is inflated and the
  calibrated intervals over-cover cloud pixels. Use the isotonic expected-error map and the reliability classes,
  which are fitted per σ level, rather than the Gaussian intervals.
- **No cross-dataset transfer.** A RICE-I model applied to RICE-II, or the reverse, is worse than the cloudy input:
  the two datasets differ in sensor, cloud type (haze vs thick cloud) and radiometry.
- **Refinement did not help.** See Section 14. Training the refiner on stage-1 estimates of matching quality (more
  scenes, more folds, or noise-matched in-sample estimates) is the obvious next step.
- **Thin cloud is hard to segment.** The segmentation recall is 0.44 on thin cloud vs 0.96 on thick cloud, so thin
  haze is partly treated as clear and left in the soft-blended output.
- **Pipeline scope.** The segmentation model (and therefore the full pipeline) is trained on RICE-II only, because
  only RICE-II has masks.
- Future work: SAR fusion with the full SEN12MS-CR, multi-temporal inputs, ensembles or heteroscedastic heads for
  aleatoric uncertainty, perceptual or adversarial losses for texture.

## 26. References

1. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32.
2. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proc. KDD*, 785-794.
3. Ebel, P., Meraner, A., Schmitt, M., & Zhu, X. X. (2021). Multisensor data fusion for cloud removal in global and all-season Sentinel-2 imagery. *IEEE Transactions on Geoscience and Remote Sensing*, 59(7), 5866-5878.
4. Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian approximation: Representing model uncertainty in deep learning. *Proc. ICML*, 1050-1059.
5. Geifman, Y., & El-Yaniv, R. (2017). Selective classification for deep neural networks. *Advances in NeurIPS 30*.
6. He, K., Sun, J., & Tang, X. (2009). Single image haze removal using dark channel prior. *Proc. CVPR*, 1956-1963.
7. Ilg, E., Çiçek, Ö., Galesso, S., Klein, A., Makansi, O., Hutter, F., & Brox, T. (2018). Uncertainty estimates and multi-hypotheses networks for optical flow. *Proc. ECCV*, 652-667.
8. Kendall, A., & Gal, Y. (2017). What uncertainties do we need in Bayesian deep learning for computer vision? *Advances in NeurIPS 30*.
9. Kuleshov, V., Fenner, N., & Ermon, S. (2018). Accurate uncertainties for deep learning using calibrated regression. *Proc. ICML*, 2796-2804.
10. Laves, M.-H., Ihler, S., Fast, J. F., Kahrs, L. A., & Ortmaier, T. (2020). Well-calibrated regression uncertainty in medical imaging with deep learning. *Proc. MIDL*, 393-412.
11. Lin, D., Xu, G., Wang, X., Wang, Y., Sun, X., & Fu, K. (2019). A remote sensing image dataset for cloud removal. *arXiv:1901.00600*.
12. Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *Proc. ICLR*.
13. Meraner, A., Ebel, P., Zhu, X. X., & Schmitt, M. (2020). Cloud removal in Sentinel-2 imagery using a deep residual neural network and SAR-optical data fusion. *ISPRS Journal of Photogrammetry and Remote Sensing*, 166, 333-346.
14. Milletari, F., Navab, N., & Ahmadi, S.-A. (2016). V-Net: Fully convolutional neural networks for volumetric medical image segmentation. *Proc. 3DV*, 565-571.
15. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *Proc. MICCAI*, 234-241.
16. Rouse, J. W., Haas, R. H., Schell, J. A., & Deering, D. W. (1974). Monitoring vegetation systems in the Great Plains with ERTS. *Third ERTS Symposium, NASA SP-351*, 309-317.
17. Tompson, J., Goroshin, R., Jain, A., LeCun, Y., & Bregler, C. (2015). Efficient object localization using convolutional networks. *Proc. CVPR*, 648-656.
18. Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image quality assessment: From error visibility to structural similarity. *IEEE Transactions on Image Processing*, 13(4), 600-612.
19. Zhao, H., Gallo, O., Frosio, I., & Kautz, J. (2017). Loss functions for image restoration with neural networks. *IEEE Transactions on Computational Imaging*, 3(1), 47-57.
