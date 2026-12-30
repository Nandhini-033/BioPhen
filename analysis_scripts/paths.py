"""Locations of the original BioPhen output folders. Set BIOPHEN_OUTPUTS to the 'outputs' folder."""
import os
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get("BIOPHEN_OUTPUTS", str(_REPO / "outputs")))
RESULTS = Path(os.environ.get("BIOPHEN_RESULTS", str(_REPO / "results")))

NATTU_DIR = ROOT / "obj1_biophen_run10a_refined_day1_day5"
NATTU_REPORT = NATTU_DIR / "reports"
RUN6_DIR = ROOT / "obj1_biophen_fm_run6_augmentation_quick_now"
RUN11_REPORT = ROOT / "obj1_biophen_run11_pretrained_backbone_paper_ready" / "reports"
POOVAN_DIR = ROOT / "obj1_biophen_run10a_poovan_cross_cultivar"
POOVAN_REPORT = POOVAN_DIR / "reports"
DOWN_DIR = ROOT / "obj1_biophen_run10b_topk_final_paper"
MAPPING_CSV = ROOT / "obj1_biophen_run10b_cv_validation" / "reports" / "run10b_final_source_class_split_mapping.csv"


def first_existing(*paths):
    for p in paths:
        if p is not None and Path(p).exists():
            return Path(p)
    return None


def nattu_candidates():
    return NATTU_REPORT / "run10a_all_sequence_candidate_images.csv"


def poovan_candidates():
    return POOVAN_REPORT / "poovan_all_sequence_candidate_images.csv"


def nattu_saved_random():
    return first_existing(NATTU_REPORT / "run10a_baseline_selected_images.csv")


def poovan_saved_selected():
    return first_existing(POOVAN_REPORT / "poovan_selected_sequence_metrics.csv")


def nattu_phenotypes():
    return first_existing(RUN6_DIR / "reports" / "run6_day1_day6_phenotypes_with_split.csv",
                          RUN6_DIR / "cache" / "run6_day1_day6_phenotypes.csv")


def poovan_phenotypes():
    return first_existing(POOVAN_DIR / "cache" / "poovan_classical_phenotypes.csv")


def out(name):
    p = RESULTS / name
    p.mkdir(parents=True, exist_ok=True)
    return p
