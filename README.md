# Is More Data Better? Evaluating Multi-Omics and Histopathology Fusion for Breast Cancer Subtyping

Code and patient split for the paper *Is More Data Better? Evaluating Multi-Omics and Histopathology Fusion for
Breast Cancer Subtyping*.

## Repository layout

```
data/splits/      patient_split.csv: the 824 patients, PAM50 subtype, train/test split, CV fold, data types available
pipeline/         the full pipeline, one script per step (run order below)
```

## Data

No TCGA data is redistributed here. Download it as follows:

- **TCGA-BRCA omics and diagnostic slides**: open access on the
  [NCI Genomic Data Commons](https://portal.gdc.cancer.gov). `pipeline/build_cohort.py` selects the files and
  `pipeline/download_omics.py` and `pipeline/slide_patches_resnet.py` download them.
- **PAM50 labels**: TCGA PanCancer Atlas study on [cBioPortal](https://www.cbioportal.org) (`brca_tcga_pan_can_atlas_2018`).
- **Patient split**: the patients, split and CV folds used in the paper are in `data/splits/patient_split.csv`.
- **UNI** (slide encoder) is a gated model. Each user must request access to
  [MahmoodLab/uni](https://huggingface.co/MahmoodLab/uni) on Hugging Face with their own account and accept its
  terms of use. Access cannot be shared. Then create a Hugging Face access token and set it as `HF_TOKEN`.
- **Reference files** are not redistributed. Download them into `out/reference/`:

| File | Source | Used by |
|---|---|---|
| `h.all.v2025.1.Hs.symbols.gmt` | MSigDB Hallmark | `pathway_enrichment.py`, `posthoc_priors_purity.py` |
| `c3.mir.mirdb.v2025.1.Hs.symbols.gmt` | MSigDB C3 MIR:MIRDB | `mirna_targets.py` |
| `ReactomePathways.gmt.zip` | Reactome | `pathway_enrichment.py` |
| `mirbase_hsa.gff3` | miRBase | `mirna_targets.py` |
| `cytoBand.hg38.txt.gz` | UCSC | `pathway_enrichment.py` |
| `gdc_gene_coords_gencode_v36.csv` | GDC reference files | `pathway_enrichment.py` |
| `TCGA_antibodies_descriptions.gencode.v36.tsv` | GDC reference files | `cross_omics_links.py`, `pathway_enrichment.py` |
| `TCGA_mastercalls.abs_tables_JSedit.fixed.txt` | TCGA PanCancer Atlas (ABSOLUTE purity) | `posthoc_priors_purity.py` |
| `HM450.hg38.manifest.gencode.v36.tsv.gz`, `HM450.hg38.manifest.tsv.gz` | GDC; Zhou lab | `methylation_annotation.py` |

All intermediate data (downloaded files, parsed matrices, the assembled dataset, slide embeddings) is written to
`out/`, which is not part of the repository.

## Environment

Python 3.13; `pip install -r requirements.txt`.

Steps marked **GPU** were run on Kaggle GPU notebooks:
1. Upload the folder written by the matching `export_*.py` script as a Kaggle dataset.
2. Attach it to a GPU notebook and set `BRCA_OUT=/kaggle/working`.
3. Where UNI is used, add `HF_TOKEN` as a notebook secret.
4. Run the script.

The slide steps stream about 855 GB of slides, one slide at a time. Patch extraction took about 20 GPU hours.

## Full reproduction, in order

All commands are run from the repository root. The scripts create `out/` (data) and `results/` (outputs);
neither is part of the repository.

| # | Step | Command |
|---|---|---|
| 1 | Cohort and split | `python pipeline/build_cohort.py` |
| 2 | Omics download and parsing | `python pipeline/download_omics.py` |
| 3 | Slide patches and ResNet-18 embeddings (**GPU**) | `python pipeline/slide_patches_resnet.py` |
| 4 | Assemble the dataset | `python pipeline/assemble_dataset.py` |
| 5 | UNI embeddings (**GPU**) | `python pipeline/export_uni_input.py`, then `slide_embed_uni.py` on the GPU, then `python pipeline/collect_uni_embeddings.py <uni_parts folder>` |
| 6 | Slide model | `python pipeline/slide_model.py` and `python pipeline/slide_model.py uni` |
| 7 | All-patch check (**GPU**) | `python pipeline/export_uni_allcheck.py`, then `slide_uni_allpatch_check.py` on the GPU, then `python pipeline/analyze_allpatch_check.py <uni_allcheck folder>` |
| 8 | Omics biomarker selection | `python pipeline/omics_feature_selection.py` |
| 9 | Omics model comparison | `python pipeline/omics_model_comparison.py`; `python pipeline/omics_model_comparison.py --export-kaggle`, then `omics_tabpfnwide.py <input> <output>` on the GPU; `python pipeline/omics_model_comparison.py --summarize` |
| 10 | Methylation probe annotation | `python pipeline/methylation_annotation.py <folder with the two HM450 manifests>` |
| 11 | Nested slide predictions (**GPU**) | `python pipeline/export_nested_image.py`, then `slide_nested_cv.py <input> <output>` on the GPU |
| 12 | Late fusion | `python pipeline/late_fusion.py --inner`; `python pipeline/late_fusion.py --import-image <nested slide output>`; `python pipeline/late_fusion.py --fuse` |
| 13 | Early fusion | `python pipeline/early_fusion.py` |
| 14 | Biomarker checks | `python pipeline/cross_omics_links.py`; `python pipeline/pathway_enrichment.py`; `python pipeline/mirna_targets.py` |
| 15 | Held-out test (run once) | `python pipeline/heldout_test.py check`; `python pipeline/heldout_test.py test` |
| 16 | Post hoc analyses | `python pipeline/posthoc_priors_purity.py out/reference/TCGA_mastercalls.abs_tables_JSedit.fixed.txt`; `python pipeline/confounders_calibration.py`; `python pipeline/posthoc_view_subsets.py`; `python pipeline/prefilter_sensitivity.py`; `python pipeline/shap_analysis.py`; `python pipeline/extra_confidence_intervals.py` |
| 17 | Attention heatmaps (**GPU**) | `python pipeline/export_heatmap_input.py`, then `slide_attention_heatmaps.py <input> <output>` on the GPU |

Each script writes to `results/<script name>/`. The slide model writes to `results/slide_model_resnet/` and
`results/slide_model_uni/`. Training-data steps never read the test patients. Only `heldout_test.py test` and the
post hoc steps after it use them.
