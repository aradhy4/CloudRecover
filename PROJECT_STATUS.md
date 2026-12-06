# CloudRecover: Project Status

Last updated: 2026-12-06

## Decisions log
| Decision | Reason |
|---|---|
| Rebuilt in place in `Downloads/CloudRecover`. Previous v1/v2 code, outputs and report were moved to `_archive_v2/` (not deleted). | User choice. The old project used CUHK-CR and EuroSAT pretraining, which the new constraints forbid, so none of its results are reused. |
| CUHK-CR moved to `data/raw/_excluded/`. Not referenced by any config. | Only RICE-I, RICE-II and SEN12MS-CR are allowed. |
| Python 3.13.2 (existing `.venv`) instead of 3.11/3.12. | 3.11/3.12 are not installed. Every required package installed and imported on 3.13. |
| Development and training on Windows 11 with an RTX 4060 Laptop GPU (8 GB, CUDA). The prompt assumed a MacBook M5. | This is the user's actual machine. Device selection is MPS > CUDA > CPU, so the code also runs on Apple Silicon. |
| RICE-II binary mask = any channel > 127. White = thick cloud; blue and yellow = thin cloud. | Masks are colour-coded, not identical-channel binary. Interpretation is from visual inspection (see the inspection report). |
| Near-duplicate groups are kept together in one split. | One group of 28 near-identical RICE-II ocean references was found; splitting it across train and test would leak. |
| Splits are made at scene-group level, not image level. Tile i+1 joins tile i's group when their shared borders differ by < 15 grey levels; near-duplicate groups are merged on top. | Consecutive ids are adjacent crops of one scene (border MAE 1.2-5.0 vs 41-45 for random pairs; RICE-I comes in 3x3 blocks of 9 tiles). The loose threshold over-merges on purpose: over-merging only costs split granularity, under-merging leaks. |
| Normalisation is uint8 / 255 to [0, 1] for inputs, targets and metrics. | Keeps reconstructions in the reference radiometric range; PSNR uses data_range = 1. |
| No processed copy of the images. Patches are cut on the fly (train: random 256 crop + flips/rot90; val/test: the 4 fixed 256 tiles). | Avoids duplicating data on a disk with little free space. |
| Splits also balance a terrain proxy (clear-reference brightness: dark < 60, medium 60-140, bright >= 140), penalising the worst split rather than the sum, with each split held within ±3 points of 70/15/15. | Phase 4 EDA showed the first RICE-II split had only desert scenes in test (KS D = 0.907 vs train). After the change, RICE-II's test set has all three terrain types and D = 0.291. |
| SEN12MS-CR is used without Sentinel-1 SAR (optical pairs only), read in place from `Downloads/Data.zip`. | User decision (2026-12-05): the S1 archives are 55.4 GB and do not fit. Phase 8 (SAR model), refinement component D, ablation E/F and the SAR-vs-optical comparison become documented limitations. No SAR is simulated. |
| SEN12MS-CR scaling: DN clipped to [0, 10000] / 10000. RGB = B4,B3,B2; NIR = B8. | Standard SEN12MS-CR practice (DSen2-CR); keeps physical reflectance. RICE stays uint8/255, so the two are different radiometric domains (relevant for cross-dataset tests). |
| SEN12MS-CR alignment is measured on unchanged pixels (|Δ RGB| <= 0.05) because there are no masks. Confident > 1 px shifts on textured scenes are excluded. | Unmasked phase correlation locked onto cloud edges (11/120 'suspect' in the smoke test, most ≤ 1 px once restricted). |
| SEN12MS-CR near-duplicate hashing only on textured clear references. | Saturated / flat previews (thick cloud, snow) all hash alike and would falsely merge scenes. |
| Classical baselines use only cloudy-image features (no mask) and predict the residual clear − cloudy. | Deployable without ground truth; a zero prediction reproduces the input. RICE-II masks are used only to balance cloud/clear pixel sampling during training. |
| U-Net predicts a residual (input + correction, zero-initialised head; DSen2-CR-style long skip). The autoencoder keeps a direct sigmoid output. | The direct-output U-Net starts from flat grey and must relearn clear pixels; the residual one starts from the identity mapping. |
| Losses are always computed in fp32, also under mixed precision. | First standard run diverged: SSIM variance terms cancel in fp16 and corrupted gradients (regression test added). |
| Standard runs use 100 epochs with patience 25 (was 60 / 12). | The first stable RICE-II U-Net stopped at epoch 19 (best epoch 7) because validation MAE on 4 scenes is noisy; outputs were hazy and worse than the input on 80% of near-clear tiles. Diagnosed from the training curve and visual checks, not from test data. |
| Weight EMA was tried and disabled (code kept, `ema_decay: null`). | With BatchNorm buffers averaged, the EMA network scored val MAE 0.104 vs 0.050 for the raw weights of the same run (worse than the input): averaged weights and averaged BN statistics do not match. |
| Every evaluation uses one inference function (`src/inference/reconstruct.py`); `scripts/verify_reconstructions.py` re-computes metrics from it, checks lossless PNG round trips and measures whole 512 px images. | User requirement: displayed images must match reported numbers (the previous project's images did not). |
| Phase 8 uses the auxiliary Sentinel-2 bands (NIR, red-edge, SWIR, cirrus) of SEN12MS-CR instead of SAR, with the same optical-only vs fusion design. Labelled as a substitute, not SAR. | No Sentinel-1 data available (see above). |
| Alignment pairs whose shift is unverifiable (featureless scenes) are kept. | 148 RICE-II pairs have unreliable phase-correlation estimates on ocean or flat desert. None is 'suspect' (a confident > 1 px shift on a textured scene). Checkerboard composites showed no visible misalignment. |
| Two optional runs skipped (2026-12-05, user decision to save about 2 h): the convolutional autoencoder on SEN12MS-CR, and the RGB+NIR -> RGB+NIR multispectral variant. | The autoencoder baseline is already compared on RICE-I and RICE-II. The 13-band -> RGB+NIR model still covers the auxiliary-input comparison (ablation F) and NDVI. No result is reported for either skipped run. |
| Verification tolerance set to half of the last reported digit (MAE/RMSE/SSIM 5e-5, PSNR 0.005 dB). | Standard-run re-inference differed by at most 3.5e-5 MAE / 0.002 dB from the batched evaluation (GPU kernel choice), above the 1e-5 / 0.001 dB tolerances chosen on smoke models. Below half a reported digit, no reported number can change. |
| Resume restores RNG states on the CPU (`src/training/trainer.py`). | `map_location` moved the saved RNG tensors to the GPU and `torch.set_rng_state` rejected them, so every `--resume` of a finished fold crashed (2026-12-05). Seg fold 1, which had stopped at epoch 24 during the RAM crash, was resumed and early-stopped with no improvement (best checkpoint still its epoch 6), so the stage-1 data and refiners trained before the fix used the final fold models. |
| The deployed CloudRecover configuration is chosen on **validation** MAE among C (stage-1 soft blend), D and G (refinement). The standard run selects **C**; refinement is reported as a negative ablation result. | Validation MAE: C 0.0431, D 0.0513, G 0.0549. Cause, diagnosed on train/val only: the out-of-fold stage-1 estimates the refiner trains on are much weaker than the main models' (initial-estimate MAE 0.063 on train OOF vs 0.043 on val; mask IoU 0.42 vs 0.53), because each fold model must generalise to unseen scenes from only 10 training scene groups. The refiner learns large corrections that overshoot at test time. The choice was made before the test split was used. |

## Phase progress
| Phase | Status |
|---|---|
| 1. Dataset and hardware inspection | Done (RICE-I, RICE-II, SEN12MS-CR). |
| 2. Project structure and environment | Done. |
| 3. Cleaning and preprocessing | Done (RICE and SEN12MS-CR). |
| 4. EDA | Done (RICE and SEN12MS-CR optical). |
| 5. Classical baselines (RF, XGBoost) | Done. |
| 6. Autoencoder, U-Net | Done (standard). Autoencoder on SEN12MS-CR skipped (user decision). Verification passed for every run. |
| 7. Cloud segmentation | Done (standard). |
| 8. Auxiliary-input fusion (multispectral, no SAR) | Done: 13 bands -> RGB+NIR. RGB+NIR -> RGB+NIR skipped (user decision). |
| 9. MC Dropout uncertainty (T = 5/10/20/30) | Done. |
| 10. Uncertainty-guided refinement | Done; did not improve validation error (negative result, see decisions). |
| 11. Reliability maps | Done (calibrated on validation). |
| 12. Ablation A-G | Done (F = Phase 8). |
| 13. Robustness | Done. |
| 14. NDVI | Done. |
| 15. GUI, notebooks, README, report, tests | Done: 7-page Streamlit GUI, notebooks 01-07 executed, `docs/results_standard_final.md`, 54 tests pass. |

## Final results (standard profile, test splits; full tables in docs/results_standard_final.md)
- Reconstruction, whole-image MAE (identity / U-Net / autoencoder / RF / XGBoost):
  RICE-II 0.0715 / 0.0504 / 0.0790 / 0.0641 / 0.0611; RICE-I 0.1257 / 0.0347 / 0.0567 / 0.0477 / 0.0494;
  SEN12MS-CR 0.1198 / 0.0208 / skipped / 0.0234 / 0.0243.
- CloudRecover final (row C) on RICE-II test: MAE 0.0393, PSNR 28.04 dB, SSIM 0.846; cloud / clear MAE 0.0593 / 0.0224
  (identity 0.1266 / 0.0239). The true-mask upper bound reaches MAE 0.0390.
- Segmentation (RICE-II test, threshold 0.482 from validation): IoU 0.642, Dice 0.782, ROC-AUC 0.911; thin-cloud recall 0.438, thick 0.956.
- Reliability classes (test pixels): high 25.0% of pixels, observed mean error 0.015; medium 72.8%, 0.046; low 2.2%, 0.079 (99.96% inside true cloud).
  Spearman(error, std) 0.54. Gaussian intervals over-cover after scaling (93% at nominal 50%), because clear pixels have near-zero std but carry about 0.02 surface-change error.
- 13-band -> RGB+NIR model on SEN12MS-CR: RGB MAE 0.0207 (RGB-only 0.0208); NDVI MAE 0.125 vs 0.178 for the cloudy input.
- Cross-dataset (RICE-I model on RICE-II and vice versa): worse than the cloudy input; the models do not transfer between the two RICE domains.

## Phase 1 results (measured)
- RICE-I: 500 cloudy/clear pairs, 512×512 RGB PNG, 0 corrupted, 0 unpaired, no masks.
- RICE-II: 736 cloudy/clear/mask triplets, 512×512 RGB PNG, 0 corrupted, 0 unpaired. Mean cloud fraction 0.297. Coverage bins 0-20/20-40/40-60/60-80/80-100 % = 377/124/103/63/69. 41 masks contain no cloud.
- Duplicates: 0 exact. 228 near-duplicate pairs, all within one group of 28 RICE-II clear references.
- Hardware: i7-13620H, 15.6 GB RAM, RTX 4060 Laptop 8 GB, about 22 GB free disk.

Files: `scripts/inspect_datasets.py`, `docs/dataset_inspection_report.md`, `results/metrics/inspection_*.{json,csv}`.

## Phase 3 results (measured)
- 0 excluded files; 0 dimension, channel or NaN problems; 0 exact duplicates; 228 near-duplicate pairs (one group).
- Alignment: 1088 aligned (shift <= 1 px), 148 unverifiable (low texture), 0 suspect.
- Splits (final, after the Phase 4 terrain balancing):
  - RICE-I: 44 scene groups. Train/val/test = 349/79/72 images (26/9/9 groups). All 54 dark-terrain images are one scene, which is in train.
  - RICE-II: 18 scene groups (largest 216). Train/val/test = 499/131/106 images (10/4/4 groups). Terrain dark/medium/bright in test = 51/25/30. Mean cloud fraction 0.260/0.389/0.360.
- Limitation: few scene groups mean a residual train/test brightness shift remains (KS D = 0.413 RICE-I, 0.291 RICE-II).

Files: `src/data/{rice,datasets}.py`, `src/preprocessing/{cleaning,duplicates,grouping,splitting,patches,augment}.py`, `scripts/prepare_data.py`, `scripts/build_notebooks.py`, `notebooks/01_dataset_inspection.ipynb`, `notebooks/02_preprocessing.ipynb`, `data/manifests/rice_manifest.csv`, `data/splits/rice_splits.csv`, `data/splits/rice_split_summary.json`, `docs/preprocessing_report.md`, `results/plots/preprocessing/*.png`, `tests/test_data.py`.

## Phase 4 results (measured; full text in docs/eda_observations.md)
- Haze (RICE-I) lowers contrast (RMS 10.5 vs 20.9; lower in 85.8% of pairs). Thick cloud (RICE-II) raises it (17.3 vs 8.0).
- Cloud coverage is not thickness: Spearman ρ = 0.022 (p = 0.56) between coverage and cloud-pixel |Δluma|. Thin cloud = 33% of cloud pixels.
- Temporal-difference floor: in mask-confirmed cloud-free pixels the reference differs from the input by mean |Δluma| 11.0 (median 8) grey levels, so copying clear pixels cannot reach zero error.
- Mask edges behave like cloud (boundary median |Δluma| 18 vs interior 23 vs clear 8), so the masks are not just a dilated buffer. This corrects the Phase 3 impression.
- Identity-baseline MAE by coverage group: 12.8 / 18.0 / 23.2 / 30.2 / 35.0 grey levels.
- 17 plots in `results/eda/`. Notebooks 03 and 04 executed. Tests: 19/19 pass.

Files: `src/visualization/{style,eda,eda_io}.py`, `scripts/run_eda.py`, `scripts/write_eda_observations.py`, `docs/eda_observations.md`, `notebooks/03_exploratory_data_analysis.ipynb`, `notebooks/04_cloud_analysis.ipynb`, `tests/test_eda.py`.

## SEN12MS-CR download check (2026-12-05, read from the zip, nothing extracted)
- `Downloads/Data.zip`: 15.4 GB compressed, 27.6 GB uncompressed, 16,193 entries.
- Contents: Sentinel-2 only. `spring|summer|fall|winter/` hold clear S2 and `<season>_cloudy/` hold cloudy S2. There are 1,967 pairs per season (7,868 in total; 41/49/58/27 scenes) and every pair matches.
- Format: 13-band uint16 GeoTIFF, 256×256, UTM CRS. It has NIR (B8), so NDVI is possible.
- `spring_cloudy/summer/` holds 448 stray files that are byte-identical copies of `summer/`. Ignore them.
- **No Sentinel-1 (VV/VH) files.** SAR-assisted phases cannot run on this archive.
- Disk: 14 GB free, so the archive cannot be fully extracted. It can be read in place through GDAL `/vsizip/` (tested and works).

## Open items / blockers
- SAR (Sentinel-1) not available: Phase 8 runs as a multispectral substitute; SAR-specific parts are limitations.
- GitHub: private repo aradhy4/CloudRecover (datasets, checkpoints and .venv excluded).
- Project complete on the standard profile. Remaining limitations are listed in README section 25.
