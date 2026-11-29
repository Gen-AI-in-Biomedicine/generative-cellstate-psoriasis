"""Project-wide paths, sample metadata and default parameters.

Every script imports from here so the team works off one source of truth.
Override the data root with the environment variable PSO_DATA_ROOT
(on PSC: /ocean/projects/cis260266p/$USER/psoriasis/data -- the class space, not $PROJECT or $HOME).
"""
import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("PSO_DATA_ROOT", Path(__file__).resolve().parents[1] / "data"))
RAW_DIR = DATA_ROOT / "raw"
PROC_DIR = DATA_ROOT / "processed"
RESULTS_DIR = Path(os.environ.get("PSO_RESULTS_ROOT", Path(__file__).resolve().parents[1] / "results"))

SEED = 0

# ---------------------------------------------------------------------------
# GSE228421 (Francis, Mahil, Capon et al., King's College London)
# 5 patients with severe psoriasis on risankizumab (anti-IL-23 p19).
# V1 = day 0 (lesional + non-lesional), V2 = day 3 (lesional), V3 = day 14 (lesional).
# Taken from the GEO series page; 20 samples in total.
# ---------------------------------------------------------------------------
GSE228421_SAMPLES = {
    "GSM7120449": ("P1", "V1", "L"), "GSM7120450": ("P1", "V1", "NL"),
    "GSM7120451": ("P1", "V2", "L"), "GSM7120452": ("P1", "V3", "L"),
    "GSM7120453": ("P2", "V1", "L"), "GSM7120454": ("P2", "V1", "NL"),
    "GSM7120455": ("P2", "V2", "L"), "GSM7120456": ("P2", "V3", "L"),
    "GSM7120457": ("P3", "V1", "L"), "GSM7120458": ("P3", "V1", "NL"),
    "GSM7120459": ("P3", "V2", "L"), "GSM7120460": ("P3", "V3", "L"),
    "GSM7120461": ("P4", "V1", "L"), "GSM7120462": ("P4", "V1", "NL"),
    "GSM7120463": ("P4", "V2", "L"), "GSM7120464": ("P4", "V3", "L"),
    "GSM7120465": ("P5", "V1", "L"), "GSM7120466": ("P5", "V1", "NL"),
    "GSM7120467": ("P5", "V2", "L"), "GSM7120468": ("P5", "V3", "L"),
}
VISIT_TO_DAY = {"V1": 0, "V2": 3, "V3": 14}

# Samples removed from all analysis, with the evidence. Applied when labels are finalised
# (03_annotate.py --labels-csv), so every downstream file and split excludes them.
#   GSM7120457 / GSM7120458 (P3 day-0 L / NL) share 100% of cell barcodes with GSM7120453 /
#   GSM7120454 (P2 day-0 L / NL), per-cell UMI totals r = 1.000 at ~46% depth, pseudobulk
#   r = 0.9997 (07_duplicate_check.py). Genetic markers (08_identity_check.py): the library is
#   GSTM1-null like P2's genuine day-3/day-14 samples, while P3's day-3/day-14 express GSTM1.
#   => GEO's P3 day-0 files are a re-sequencing of P2's day-0 library; P3's real day 0 is missing.
EXCLUDE_GSMS = {
    "GSM7120457": "P3 D0 lesional: duplicate of P2 D0 lesional library (GSM7120453)",
    "GSM7120458": "P3 D0 non-lesional: duplicate of P2 D0 non-lesional library (GSM7120454)",
}
TREATMENT = "risankizumab (anti-IL-23)"

# ---------------------------------------------------------------------------
# QC defaults. Skin is enzymatically dissociated, so mitochondrial fraction runs
# higher than in PBMCs; 20% is a common cap for skin. Check the violin plots
# before trusting any of these.
# ---------------------------------------------------------------------------
QC = dict(
    min_genes=200,          # hard floor per cell
    min_cells=3,            # gene must be seen in >= 3 cells
    nmads_counts=5,         # per-sample MAD outlier filter on log counts / log genes
    nmads_mt=3,             # per-sample MAD filter on pct mito ...
    max_pct_mt=20.0,        # ... with this hard cap on top
    doublet_score_max=None, # None -> use scrublet's own predicted_doublet call
)

N_HVG = 2000
N_PCS = 50
LEIDEN_RES = 0.8
