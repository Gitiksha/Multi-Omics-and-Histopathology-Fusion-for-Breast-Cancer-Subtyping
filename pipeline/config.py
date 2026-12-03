"""Settings shared by all scripts: output folders, GDC and cBioPortal sources, the GDC file type used
for each omics data type, slide-patch settings, and the split (seed 42, 30% test, 5 CV folds).
The environment variables BRCA_OUT and BRCA_TMP override the output and temporary folders.
"""
import os

OUT_DIR = os.environ.get("BRCA_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out"))
TMP_DIR = os.environ.get("BRCA_TMP", os.path.join(OUT_DIR, "tmp"))

GDC_FILES = "https://api.gdc.cancer.gov/files"
GDC_DATA = "https://api.gdc.cancer.gov/data"
CBIO_STUDY = "brca_tcga_pan_can_atlas_2018"
PROJECT = "TCGA-BRCA"

OMICS = {
    "mrna":        {"data_type": "Gene Expression Quantification", "workflow": "STAR - Counts"},
    "methylation": {"data_type": "Methylation Beta Value",
                    "platform_priority": ["Illumina Human Methylation 450", "Illumina Human Methylation 27"]},
    "mirna":       {"data_type": "miRNA Expression Quantification", "workflow": "BCGSC miRNA Profiling"},
    "cnv":         {"data_type": "Gene Level Copy Number", "workflow": "ASCAT3"},
    "mutation":    {"data_type": "Masked Somatic Mutation"},
    "rppa":        {"data_type": "Protein Expression Quantification"},
}
CORE_OMICS = ["mrna", "methylation", "mirna", "cnv", "mutation"]
OPTIONAL_OMICS = ["rppa"]

CLASSES = ["BRCA_Basal", "BRCA_Her2", "BRCA_LumA", "BRCA_LumB"]

VERSION = "v2"
TARGET_MAG = 20
PATCH_PX = 512
MODEL_PX = 512
TISSUE_MIN = 0.20
TISSUE_MIN_LENIENT = 0.05
BLUR_MAX_THR = 100.0
BLUR_REL = 0.25
BLUR_FLOOR = 3.0
MIN_KEEP = 200
KMEANS_K = 500
EMBED_BATCH = 64
PARTS_NAME = "image_parts_v2"

SPLIT_SEED = 42
TEST_FRACTION = 0.30
N_CV_FOLDS = 5
