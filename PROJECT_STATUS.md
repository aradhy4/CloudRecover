# CloudRecover: Project Status

Last updated: 2026-12-05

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

## Phase progress
| Phase | Status |
|---|---|
| 1. Dataset and hardware inspection | RICE-I and RICE-II done. SEN12MS-CR pending (download in progress). |
| 2. Project structure and environment | Done: folders, `configs/default.yaml`, `src/utils` (config, device, seed), requirements, packages installed. |
| 3. Cleaning and preprocessing (RICE) | Done. SEN12MS-CR loader pending its data. |
| 4. EDA (RICE) | Done. SAR EDA pending SEN12MS-CR. |
| 4. EDA (SEN12MS-CR optical) | Done (plots 18-23, docs/eda_observations.md section 11). |
| 5. Classical baselines (RF, XGBoost) | Done (standard run; docs/results_ml_baselines_standard.md). |
| 6. Autoencoder, U-Net | Code + smoke + verification done; standard runs restarted with a longer schedule (after a PC crash on 2026-12-05). |
| 7. Cloud segmentation | Code + smoke done; standard run queued after Phase 6. |
| 8. Auxiliary-input fusion (multispectral, no SAR) | Code + smoke done; standard runs queued after Phase 7. |
| 9-15 | Not started. |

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
- GitHub: private repo aradhy4/CloudRecover; pushed after each phase (datasets, checkpoints and .venv excluded).
