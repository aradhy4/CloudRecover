"""Builds and executes the project notebooks from cell definitions kept under version control.

Usage: python scripts/build_notebooks.py [01 02 ...]   (default: all defined notebooks)
Each notebook only reads outputs of the pipeline scripts and the src package, so results shown
in a notebook are exactly the results the scripts produced.
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = '''import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 160)
%matplotlib inline'''


def nb_01():
    return [
        ("md", "# 01 · Dataset Inspection\n\nRead-only inspection of RICE-I, RICE-II and SEN12MS-CR. All numbers come from "
               "`scripts/inspect_datasets.py` (outputs in `results/metrics/`)."),
        ("code", SETUP),
        ("code", 'S = json.loads((ROOT/"results/metrics/inspection_summary.json").read_text())\npd.Series(S["system"])'),
        ("md", "## Counts, formats, resolutions, pairing"),
        ("code", 'rows=[]\nfor d in S["datasets"]:\n    if "counts" in d:\n        rows.append({"dataset":d["dataset"],**{f"n_{k}":v for k,v in d["counts"].items()},'
                 '"paired":d["paired_ids"],"corrupted":len(d["corrupted"]),"resolutions":d["resolutions"],"modes":d["modes"],'
                 '"formats":d["formats"],"nan/inf":d["any_nan_inf"],"pair dim mismatches":len(d["pair_dimension_mismatches"])})\n'
                 '    else:\n        rows.append({"dataset":d["dataset"],"status":d.get("status")})\npd.DataFrame(rows).T'),
        ("md", "## Intensity statistics (uint8 grey levels)"),
        ("code", 'pd.DataFrame({(d["dataset"],role):v for d in S["datasets"] if "intensity" in d for role,v in d["intensity"].items()}).round(2)'),
        ("md", "## RICE-II masks\n\nMasks are colour coded rather than identical-channel binary. Decoding used throughout the project: "
               "black = clear, white = thick cloud, blue-only or yellow (R+G) = thin cloud (interpretation from visual inspection)."),
        ("code", 'pd.Series({k:v for k,v in S["datasets"][1]["mask"].items() if k!="unique_value_sets"})'),
        ("code", '''from src.data.rice import load_rgb_uint8, mask_classes
R2 = ROOT/"data/raw/RICE2"
ids=[0,103,105,370,615]
fig,ax=plt.subplots(len(ids),3,figsize=(9,3*len(ids)))
cmap=plt.matplotlib.colors.ListedColormap(["black","deepskyblue","white"])
for r,i in enumerate(ids):
    cls=mask_classes(load_rgb_uint8(R2/f"mask/{i}.png"))
    for a,im,t in zip(ax[r],[load_rgb_uint8(R2/f"cloud/{i}.png"),load_rgb_uint8(R2/f"label/{i}.png"),cls],
                      [f"cloudy {i}","clear reference",f"classes thin={np.mean(cls==1):.2f} thick={np.mean(cls==2):.2f}"]):
        a.imshow(im,cmap=cmap if im.ndim==2 else None,vmin=0,vmax=2); a.set_title(t,fontsize=9); a.axis("off")
plt.tight_layout(); plt.savefig(ROOT/"results/plots/preprocessing/rice2_mask_classes.png",dpi=90); plt.show()'''),
        ("md", "## Duplicates"),
        ("code", 'dup=pd.read_csv(ROOT/"results/metrics/inspection_duplicates.csv")\nprint(dup.type.value_counts())\n'
                 'ids=sorted({int(Path(p).stem) for p in pd.concat([dup.a,dup.b])})\nprint(len(ids),"images involved, ids",ids)'),
        ("code", '''fig,ax=plt.subplots(1,6,figsize=(15,3))
for a,i in zip(ax,ids[:6]):
    a.imshow(load_rgb_uint8(R2/f"label/{i}.png")); a.set_title(f"RICE2 label {i}",fontsize=9); a.axis("off")
plt.tight_layout(); plt.show()'''),
        ("md", "All near-duplicates are homogeneous open-ocean clear references from one id range; they are kept in a single "
               "split (see notebook 02).\n\n## SEN12MS-CR (optical part)\n\nThe downloaded archive (`Data.zip`) is read in place "
               "by `scripts/prepare_sen12mscr.py`. It holds Sentinel-2 cloudy/clear pairs only: **no Sentinel-1 SAR** "
               "(the S1 archives total 55.4 GB and do not fit on this machine; user decision to proceed without them)."),
        ("code", 'from src.data.sen12mscr import scan_sen12mscr, read_s2, S2_BANDS\nfrom src.utils.config import load_config, resolve_path\n'
                 'ARCH = resolve_path(load_config()["paths"]["sen12mscr_zip"])\nP12, INFO = scan_sen12mscr(ARCH)\n'
                 'print(INFO)\nP12.groupby("season").agg(pairs=("uid", "size"), scenes=("scene_id", "nunique"), missing=("missing", "sum"))'),
        ("code", 'a = read_s2(ARCH, P12.clear_path.iloc[0])\nprint(a.shape, a.dtype)\n'
                 'pd.DataFrame({"band": S2_BANDS, "min": a.reshape(13, -1).min(1), "mean": a.reshape(13, -1).mean(1).round(0), '
                 '"max": a.reshape(13, -1).max(1)}).T'),
        ("code", 'S12 = json.loads((ROOT/"data/splits/sen12mscr_split_summary.json").read_text())\n'
                 'pd.Series({k: v for k, v in S12.items() if k not in ("per_split", "scan")})'),
    ]


def nb_02():
    return [
        ("md", "# 02 · Preprocessing, Scene Grouping and Leakage-Safe Splits\n\nShows the outputs of `scripts/prepare_data.py` "
               "(`data/manifests/rice_manifest.csv`, `data/splits/`). Original images are never copied or modified; "
               "patches are cut on the fly."),
        ("code", SETUP),
        ("code", 'M = pd.read_csv(ROOT/"data/manifests/rice_manifest.csv")\nSUM = json.loads((ROOT/"data/splits/rice_split_summary.json").read_text())\n'
                 'M.head()'),
        ("md", "## Validation checks"),
        ("code", 'pd.Series({"samples":len(M),"excluded (unreadable/missing)":int(M.excluded.sum()),'
                 '"dimension mismatches":int((M.dims_match==False).sum()),"channel problems":int((M.channels_ok==False).sum()),'
                 '"non-finite":int((M.finite==False).sum()),"exact duplicate pairs":SUM["exact_duplicate_pairs"],'
                 '"near-duplicate pairs":SUM["near_duplicate_pairs"],**{f"alignment: {k}":v for k,v in SUM["alignment_status"].items()}})'),
        ("md", "### Alignment\nPhase correlation on gradient magnitude between each cloudy image and its reference. Large shift estimates "
               "only occur on featureless scenes, where no structure exists to align on."),
        ("code", '''M["shift"]=np.hypot(M.shift_dx,M.shift_dy)
fig,ax=plt.subplots(1,2,figsize=(12,4))
for st,g in M.groupby("alignment_status"):
    ax[0].scatter(g.texture,g["shift"].clip(upper=400),s=8,label=f"{st} ({len(g)})")
ax[0].set_xscale("log"); ax[0].set_xlabel("texture (Laplacian std of reference)"); ax[0].set_ylabel("estimated shift (px)"); ax[0].legend()
ax[1].hist(M.shift_resp,bins=50); ax[1].set_xlabel("phase-correlation peak response"); ax[1].set_title("correlation confidence")
plt.tight_layout(); plt.savefig(ROOT/"results/plots/preprocessing/alignment.png",dpi=90); plt.show()'''),
        ("md", "## Why scene-level grouping is needed\n\nConsecutive ids are usually adjacent tiles of one scene. The border score is the "
               "mean absolute difference between touching edges of tile *i* and tile *i+1* (best of four sides)."),
        ("code", '''fig,ax=plt.subplots(1,2,figsize=(12,4))
for a,(name,g) in zip(ax,M.groupby("dataset")):
    a.hist(g.border_score_prev.dropna(),bins=60,range=(0,80)); a.axvline(SUM["border_threshold"],color="r",ls="--",label="threshold")
    a.set_title(f"{name}: border score between consecutive ids"); a.set_xlabel("grey levels"); a.legend()
plt.tight_layout(); plt.savefig(ROOT/"results/plots/preprocessing/border_scores.png",dpi=90); plt.show()
r1=M[M.dataset=="RICE1"].sort_values("sample_id")
new=r1.sample_id[r1.border_score_prev>=SUM["border_threshold"]]
print("RICE-I group starts that are multiples of 9:",(new%9==0).sum(),"of",len(new))'''),
        ("code", '''from src.data.rice import load_rgb_uint8
fig,ax=plt.subplots(3,3,figsize=(7,7))
for k,a in enumerate(ax.flat):
    a.imshow(load_rgb_uint8(ROOT/r1.clear_path.iloc[k])); a.set_title(f"RICE1 id {k}",fontsize=8); a.axis("off")
plt.suptitle("RICE-I ids 0-8 (one 3x3 scene block)"); plt.tight_layout(); plt.show()'''),
        ("md", "## Splits"),
        ("code", '''rows=[]
for name,d in SUM["per_dataset"].items():
    for sp in ("train","val","test"):
        rows.append({"dataset":name,"split":sp,**{k:v for k,v in d[sp].items() if k!="coverage_bins"}})
pd.DataFrame(rows)'''),
        ("code", '''r2=M[M.dataset=="RICE2"]
order=["0-20%","20-40%","40-60%","60-80%","80-100%"]
ct=pd.crosstab(r2.split,r2.coverage_bin,normalize="index")[order].loc[["train","val","test"]]
ct.plot.bar(stacked=True,figsize=(7,4),colormap="Blues"); plt.ylabel("fraction of images"); plt.title("RICE-II cloud coverage by split")
plt.tight_layout(); plt.savefig(ROOT/"results/plots/preprocessing/rice2_coverage_by_split.png",dpi=90); plt.show()'''),
        ("code", '''from src.preprocessing.splitting import assert_no_leakage
assert_no_leakage(M[~M.excluded]); print("no uid or scene group appears in more than one split")
print("RICE-II test scene groups:",SUM["per_dataset"]["RICE2"]["test"]["groups"],"(limited geographic diversity; see limitations)")'''),
        ("md", "## Dataset objects and paired augmentation\nTraining uses a random 256x256 crop per image per epoch plus "
               "identical flips / 90° rotations on cloudy, clear and mask. Validation/test use the four fixed tiles of each image."),
        ("code", '''from src.data.datasets import RICEPairDataset
Mabs=M.copy()
for c in ("cloudy_path","clear_path","mask_path"): Mabs[c]=Mabs[c].map(lambda x: str(ROOT/x) if isinstance(x,str) else x)
for sp in ("train","val","test"):
    print(sp, "samples per epoch:", len(RICEPairDataset(Mabs, sp, cache=False)))
ds=RICEPairDataset(Mabs,"train",datasets=["RICE2"],max_samples=4,cache=False,seed=3)
fig,ax=plt.subplots(3,4,figsize=(11,8.5))
for j in range(4):
    b=ds[0]
    ax[0,j].imshow(b["cloudy"].permute(1,2,0)); ax[1,j].imshow(b["clear"].permute(1,2,0)); ax[2,j].imshow(b["mask"][0],cmap="gray")
    ax[0,j].set_title(f"draw {j}: origin {b['origin'].tolist()}",fontsize=8)
for a in ax.flat: a.axis("off")
ax[0,0].set_ylabel("cloudy"); plt.suptitle("Same training image, four random crops + paired augmentations")
plt.tight_layout(); plt.savefig(ROOT/"results/plots/preprocessing/augmentation_examples.png",dpi=80); plt.show()'''),
        ("md", "## SEN12MS-CR (optical part)\n\n`scripts/prepare_sen12mscr.py` decodes every pair from the zip (nothing extracted). "
               "No cloud masks exist and none are created. Alignment is measured only on pixels whose RGB reflectance changes "
               "by <= 0.05 (a cloud-free proxy); pairs confidently shifted by > 1 px on textured scenes are excluded. "
               "Whole scenes are split (patches of one scene overlap), balancing season and identity MAE."),
        ("code", 'S12 = json.loads((ROOT/"data/splits/sen12mscr_split_summary.json").read_text())\n'
                 'print({k: S12[k] for k in ("pairs", "excluded", "exclude_reasons", "scenes", "groups", "alignment_status", '
                 '"near_duplicate_pairs_cross_scene", "clear_refs_mostly_saturated_gt50pct")})\n'
                 'pd.DataFrame({sp: {**{k: v for k, v in d.items() if k != "seasons"}, **d["seasons"]} for sp, d in S12["per_split"].items()})'),
        ("code", 'from src.data.loaders import load_manifest\nfrom src.preprocessing.splitting import assert_no_leakage\n'
                 'M12 = load_manifest("SEN12MSCR"); assert_no_leakage(M12[~M12.excluded]); print("no leakage")\n'
                 'pd.crosstab(M12.alignment_status, M12.season)'),
        ("code", '''from src.data.datasets import SEN12MSCRDataset
ds = SEN12MSCRDataset(M12, "train", bands="rgbn", max_samples=4, seed=1)
fig, ax = plt.subplots(2, 4, figsize=(11, 5.6))
for j in range(4):
    b = ds[j]
    ax[0, j].imshow((b["cloudy"][:3].permute(1, 2, 0) / 0.3).clamp(0, 1)); ax[0, j].set_title(b["uid"], fontsize=8)
    ax[1, j].imshow((b["clear"][:3].permute(1, 2, 0) / 0.3).clamp(0, 1))
for a in ax.flat: a.axis("off")
plt.suptitle("SEN12MS-CR training samples (RGB, reflectance stretch 0-0.3); tensors have 4 bands (R, G, B, NIR)")
plt.tight_layout(); plt.show()'''),
    ]


EDA_SETUP = SETUP + '''
from src.visualization import eda, style
from src.visualization.eda_io import load_eda
style.apply()
RES = load_eda(ROOT/"results/eda")
DF = RES["per_image"]
SUMM = json.loads((ROOT/"results/eda/eda_summary.json").read_text())
M = pd.read_csv(ROOT/"data/manifests/rice_manifest.csv")
for c in ("cloudy_path","clear_path","mask_path"): M[c]=M[c].map(lambda x: str(ROOT/x) if isinstance(x,str) else x)'''


def nb_03():
    return [
        ("md", "# 03 · Exploratory Data Analysis (images)\n\nStatistics are computed once by `scripts/run_eda.py` "
               "(one pass over every RICE image) and loaded here; plots are redrawn from those statistics. "
               "Written interpretation: `docs/eda_observations.md`. SEN12MS-CR (optical only; no SAR in the archive) is at the end."),
        ("code", EDA_SETUP),
        ("md", "## Dataset overview"),
        ("code", 'INSP = json.loads((ROOT/"results/metrics/inspection_summary.json").read_text())\n'
                 'eda.plot_dataset_overview(INSP); plt.show()'),
        ("code", 'pd.DataFrame({d["dataset"]: {"missing/unpaired": len(d.get("unpaired", {})), "corrupted": len(d.get("corrupted", [])), '
                 '"resolutions": d.get("resolutions"), "channels/mode": d.get("modes"), "formats": d.get("formats")} '
                 'for d in INSP["datasets"] if "counts" in d})'),
        ("md", "## Pixel intensity statistics"),
        ("code", 'pd.DataFrame({(d, r, ch): v for d, rr in SUMM["pixel_stats"].items() for r, cc in rr.items() '
                 'for ch, v in cc.items()}).T.round(1)'),
        ("code", 'eda.plot_rgb_histograms(RES["hist"], "RICE1"); plt.show()\n'
                 'eda.plot_rgb_histograms(RES["hist"], "RICE2"); plt.show()'),
        ("md", "## Brightness and contrast"),
        ("code", 'eda.plot_brightness_contrast(DF); plt.show()\neda.plot_mean_std_scatter(DF); plt.show()'),
        ("code", 'pd.DataFrame({d: {k: (round(v["mean"], 2) if isinstance(v, dict) and "mean" in v else v) for k, v in p.items() '
                 'if k != "ks_train_vs_test_clear_brightness"} for d, p in SUMM["per_dataset"].items()})'),
        ("md", "## RGB channel correlation"),
        ("code", 'eda.plot_correlations(RES["corr"]); plt.show()\npd.DataFrame(SUMM["correlation"])'),
        ("md", "## Cloudy versus clear"),
        ("code", 'eda.plot_cloudy_vs_clear_difference(DF); plt.show()'),
        ("code", 'eda.plot_representative(M, DF, "RICE1"); plt.show()\neda.plot_representative(M, DF, "RICE2"); plt.show()'),
        ("md", "## Split representativeness\nECDFs of clear-reference brightness per split and two-sample KS statistics (train vs test)."),
        ("code", 'eda.plot_split_distributions(DF); plt.show()\n'
                 '{d: p["ks_train_vs_test_clear_brightness"] for d, p in SUMM["per_dataset"].items()}'),
        ("md", "## SEN12MS-CR (optical part)\nStatistics from `scripts/prepare_sen12mscr.py` and `scripts/run_eda_sen12mscr.py`. "
               "SAR EDA is not possible: the archive contains no Sentinel-1 data."),
        ("code", 'from src.visualization import eda_sen12mscr as E12\n'
                 'D12 = pd.read_csv(ROOT/"data/manifests/sen12mscr_manifest.csv"); D12["excluded"] = D12.excluded.astype(bool)\n'
                 'A12 = dict(np.load(ROOT/"results/eda/sen12mscr_arrays.npz"))\n'
                 'S12E = json.loads((ROOT/"results/eda/sen12mscr_eda_summary.json").read_text())\nE12.band_table(A12).round(3)'),
        ("code", 'E12.plot_band_histograms(A12); plt.show()\nE12.plot_band_means(A12); plt.show()'),
        ("code", 'E12.plot_difficulty(D12); plt.show()\npd.DataFrame(S12E["median_by_season"]).T'),
        ("code", 'E12.plot_split_composition(D12); plt.show()\nS12E["ks_train_vs_test_identity_mae"]'),
        ("code", 'E12.plot_representative(D12); plt.show()\nE12.plot_band_correlation(A12); plt.show()'),
        ("md", "## Observations"),
        ("code", 'from IPython.display import Markdown\nMarkdown((ROOT/"docs/eda_observations.md").read_text(encoding="utf-8"))'),
    ]


def nb_04():
    return [
        ("md", "# 04 · Cloud Analysis (RICE-II masks)\n\nCloud statistics use only real RICE-II masks; RICE-I has no masks "
               "and none are invented. Mask decoding: white = thick, blue/yellow = thin. Coverage (fraction of pixels) is "
               "analysed separately from optical thickness."),
        ("code", EDA_SETUP + '\nC = SUMM["cloud"]'),
        ("md", "## Coverage distribution and severity groups"),
        ("code", 'eda.plot_coverage_histogram(DF); plt.show()\n'
                 'pd.Series({k: C[k] for k in ("n_masks", "coverage_mean", "coverage_median", "coverage_std", '
                 '"zero_cloud_images", "full_cloud_images_ge_99pct", "thin_share_of_cloud_pixels")}).round(3)'),
        ("code", 'r2 = DF.dropna(subset=["cloud_fraction"])\n'
                 'r2.groupby("coverage_bin", observed=False).agg(images=("uid", "size"), mean_coverage=("cloud_fraction", "mean"), '
                 'thin_share=("thin_fraction", "mean"), thick_share=("thick_fraction", "mean"), '
                 'identity_MAE=("mae_cloudy_vs_clear", "mean")).round(3)'),
        ("code", 'pd.crosstab(r2.coverage_bin, r2.split).reindex(columns=["train", "val", "test"])'),
        ("md", "## Thin versus thick"),
        ("code", 'eda.plot_thin_thick(DF); plt.show()'),
        ("md", "## Cloud and cloud-free pixel distributions"),
        ("code", 'eda.plot_region_intensity(RES["region_hist"]); plt.show()\npd.DataFrame(C["region_luma"]).T.round(1)'),
        ("md", "## Cloudy-vs-clear difference by mask region\nThe cloud-free curve is the temporal-difference floor "
               "between the two acquisitions."),
        ("code", 'eda.plot_difference_by_region(RES["diff_hist"]); plt.show()\npd.DataFrame(C["diff_by_region"]).T.round(3)'),
        ("md", "## Coverage is not optical thickness"),
        ("code", 'eda.plot_coverage_vs_thickness(DF); plt.show()\nC["spearman_coverage_vs_diff_in_cloud"]'),
        ("md", "## Spatial distribution and difficulty by coverage"),
        ("code", 'eda.plot_mask_heatmap(RES["mask_mean"]); plt.show()\neda.plot_difficulty_by_coverage(DF); plt.show()'),
    ]


BUILDERS = {"01": ("01_dataset_inspection.ipynb", nb_01), "02": ("02_preprocessing.ipynb", nb_02),
            "03": ("03_exploratory_data_analysis.ipynb", nb_03), "04": ("04_cloud_analysis.ipynb", nb_04)}


def build(key: str) -> None:
    name, fn = BUILDERS[key]
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(src) if kind == "md" else nbformat.v4.new_code_cell(src) for kind, src in fn()]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(NB)}})
    nbformat.write(nb, NB / name)
    print("executed", name)


if __name__ == "__main__":
    for k in (sys.argv[1:] or BUILDERS):
        build(k)
