r"""
N2 — PILOT with more diverse candidates (higher img2img strength, more candidates per fruit-day).
Reuses the Run 12 split, phenotypes, estimator and prior from the same output folder.

N1 — Clean BioPhen pipeline for one cultivar (fruit-level held-out design).

Identical to the Poovan pipeline (notebook 03): index and de-duplicate all photos, fruit-level split
(prior_train / prior_val / held-out evaluation), classical PGL/PB labels (Mask R-CNN + colour rules),
EfficientNet-B0 phenotype estimator trained ONLY on prior_train fruits (early stopping on prior_val),
biological prior fitted ONLY on prior fruits, and frozen Stable Diffusion v1.5 img2img candidates
generated ONLY for held-out evaluation fruits.

Usage (Nattu, all room-temperature fruits n031-n189):
  python N1_clean_pipeline.py --cultivar nattu --dataset-root "<DATA>\ambient" ^
      --project-root "<PROJECT>" --min-fruit-number 31 --eval-fraction 0.20 --max-eval 32
Re-running the same command resumes: cached phenotypes, the trained estimator and generated
images are reused.
"""
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--cultivar", required=True, choices=["nattu", "poovan"])
_ap.add_argument("--dataset-root", required=True)
_ap.add_argument("--project-root", required=True)
_ap.add_argument("--out-name", default=None)
_ap.add_argument("--min-fruit-number", type=int, default=0)
_ap.add_argument("--eval-fraction", type=float, default=0.20)
_ap.add_argument("--max-eval", type=int, default=32)
_ap.add_argument("--sequences", type=int, default=16)
_ap.add_argument("--strength-offset", type=float, default=0.20)
_ap.add_argument("--limit-fruits", type=int, default=10)
_ap.add_argument("--tag", default="diverse")
_ap.add_argument("--stop-after", default="generate", choices=["index", "phenotypes", "estimator", "prior", "generate"])
ARGS = _ap.parse_args()


def display(obj):
    print(obj.to_string() if hasattr(obj, "to_string") else obj)

# CELL 1 — IMPORTS AND CONFIGURATION

from pathlib import Path
from collections import defaultdict
import gc
import json
import math
import random
import re
import shutil
import time
import warnings
import zipfile

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageFile
from pillow_heif import register_heif_opener

from scipy.optimize import least_squares
from scipy.special import expit
from scipy.stats import wilcoxon
from sklearn.isotonic import IsotonicRegression

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from torchvision.models.detection import (
    maskrcnn_resnet50_fpn_v2,
    MaskRCNN_ResNet50_FPN_V2_Weights,
)

from diffusers import StableDiffusionImg2ImgPipeline, DPMSolverMultistepScheduler

register_heif_opener()
ImageFile.LOAD_TRUNCATED_IMAGES = True
warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# PATHS
# ------------------------------------------------------------------
PROJECT_ROOT = Path(ARGS.project_root)
DATASET_ROOT = Path(ARGS.dataset_root)
OUTPUT_PARENT = PROJECT_ROOT / "outputs"

CULTIVAR = ARGS.cultivar
FRUIT_LETTER = CULTIVAR[0]
RUN10A_DIR = OUTPUT_PARENT / (ARGS.out_name or f"obj1_biophen_run12_{CULTIVAR}_clean_heldout")
CACHE_DIR = RUN10A_DIR / "cache"
MODEL_DIR = RUN10A_DIR / "models"
RAW_DIR = RUN10A_DIR / f"all_sequence_candidates_{ARGS.tag}"
RANDOM_DIR = RUN10A_DIR / "random_valid_selected"
VISUAL_DIR = RUN10A_DIR / "visual_only_selected"
STATE_DIR = RUN10A_DIR / "state_only_selected"
BIOPHEN_DIR = RUN10A_DIR / "biophen_selected"
REPORT_DIR = RUN10A_DIR / "reports"
FIGURE_DIR = RUN10A_DIR / "figures"

for folder in [
    RUN10A_DIR, CACHE_DIR, MODEL_DIR, RAW_DIR, RANDOM_DIR,
    VISUAL_DIR, STATE_DIR, BIOPHEN_DIR, REPORT_DIR, FIGURE_DIR,
]:
    folder.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# EXPERIMENT SETTINGS
# ------------------------------------------------------------------
VALID_DAYS = [1, 2, 3, 4, 5]
N_DAYS = len(VALID_DAYS)
DELTA_S = 1.0 / (N_DAYS - 1)
DAY_TO_S = {day: (day - 1) * DELTA_S for day in VALID_DAYS}
RANDOM_SEED = 42

# Raw-data audit and phenotype-label extraction
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".tif", ".tiff"}
MAX_VIEWS_PER_FRUIT_DAY_FOR_PHENO = 4
import os
USE_MASKRCNN = os.environ.get("BIOPHEN_TEST_NO_DOWNLOAD") is None
MASK_SCORE_THRESHOLD = 0.45
MASK_MAX_DIM = 512
REUSE_PHENOTYPE_TABLE = True

# Fruit-level split. Evaluation fruits remain completely held out from
# prior fitting and phenotype-surrogate training.
EVAL_FRACTION = ARGS.eval_fraction
MAX_EVAL_FRUITS = ARGS.max_eval
MIN_EVAL_FRUITS = 10
MIN_PRIOR_FRUITS = 12
PRIOR_VAL_FRACTION = 0.20

# Phenotype surrogate
PHENO_BATCH_SIZE = 24
PHENO_HEAD_EPOCHS = int(os.environ.get("BIOPHEN_TEST_EPOCHS", 3))
PHENO_FINETUNE_EPOCHS = int(os.environ.get("BIOPHEN_TEST_EPOCHS", 5))
LR_PHENO_HEAD = 8e-4
LR_PHENO_FINETUNE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0
REUSE_PHENONET = True

# Frozen pretrained img2img generation
SD_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SEQUENCES_PER_FRUIT = ARGS.sequences
RESOLUTION = 512
NUM_INFERENCE_STEPS = 28
GUIDANCE_SCALE = 7.0
MAX_RETRIES_PER_IMAGE = 5
RESUME_GENERATION = True

STRENGTH_BY_DAY = {
    1: 0.28,
    2: 0.30,
    3: 0.32,
    4: 0.34,
    5: 0.36,
}
STRENGTH_BY_DAY = {d: round(v + ARGS.strength_offset, 3) for d, v in STRENGTH_BY_DAY.items()}
MIN_STRENGTH = 0.25
MAX_STRENGTH = max(0.42, max(STRENGTH_BY_DAY.values()))
print("Strength by day:", STRENGTH_BY_DAY, "| candidates per fruit-day:", ARGS.sequences, "| tag:", ARGS.tag)

# Exact BioPhen selection weights used in the main experiment
W_RANGE = 1.00
W_KINETIC = 0.35
W_MONOTONIC = 0.20
W_QUALITY = 0.10
W_SIMILARITY = 0.10
W_REJECT = 1000.0

MIN_SHARPNESS = 45.0
MIN_MEAN_INTENSITY = 12.0
MAX_MEAN_INTENSITY = 248.0
MONOTONIC_TOLERANCE = 0.02
BOOTSTRAP_REPEATS = 200

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PIPE_DTYPE = torch.float16 if DEVICE.type == "cuda" else torch.float32
SCORE_DEVICE = torch.device("cpu")
USE_AMP = DEVICE.type == "cuda"


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


seed_everything(RANDOM_SEED)
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

print("Device:", DEVICE)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1))
print("Dataset:", DATASET_ROOT)
print("Cultivar:", CULTIVAR)
print("Output:", RUN10A_DIR)

# CELL 2 — INDEX, DEDUPLICATE, PARSE FRUIT IDS, AND CREATE HELD-OUT SPLIT

filename_pattern = re.compile(
    r"(?i)^day(?P<day>[1-5])[_\-\s]*(?P<fruit>"+FRUIT_LETTER+r"\d+)(?:\s*\((?P<view>\d+)\))?"
)

extension_priority = {
    ".jpg": 0, ".jpeg": 1, ".png": 2, ".webp": 3,
    ".bmp": 4, ".tif": 5, ".tiff": 6, ".heic": 7,
}


def load_rgb(path, max_dim=None):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        if max_dim is not None and max(image.size) > max_dim:
            scale = max_dim / max(image.size)
            image = image.resize(
                (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                Image.Resampling.LANCZOS,
            )
        return np.asarray(image)


def quick_sharpness(path):
    try:
        rgb = load_rgb(path, max_dim=384)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    except Exception:
        return -1.0


rows = []
for day in VALID_DAYS:
    folder = DATASET_ROOT / f"day{day}" / CULTIVAR
    if not folder.exists():
        raise FileNotFoundError(f"Missing cultivar folder: {folder}")

    for path in folder.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in VALID_EXTS:
            continue

        match = filename_pattern.search(path.stem)
        if match is None:
            rows.append({
                "day": day,
                "fruit_id": None,
                "view_id": None,
                "image_path": str(path),
                "filename": path.name,
                "extension": path.suffix.lower(),
                "parse_status": "failed",
            })
            continue

        parsed_day = int(match.group("day"))
        fruit_id = match.group("fruit").lower()
        view_id = int(match.group("view")) if match.group("view") else 1
        rows.append({
            "day": parsed_day,
            "fruit_id": fruit_id,
            "view_id": view_id,
            "image_path": str(path),
            "filename": path.name,
            "extension": path.suffix.lower(),
            "parse_status": "success",
        })

raw_index = pd.DataFrame(rows)
if ARGS.min_fruit_number > 0:
    _num = raw_index["fruit_id"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    _excluded = raw_index[_num < ARGS.min_fruit_number]
    print(f"Excluding {_excluded.fruit_id.nunique()} fruit IDs below {FRUIT_LETTER}{ARGS.min_fruit_number:03d} ({len(_excluded)} files)")
    raw_index = raw_index[~(_num < ARGS.min_fruit_number)].reset_index(drop=True)
failed = raw_index[raw_index.parse_status != "success"].copy()
parsed = raw_index[raw_index.parse_status == "success"].copy()

if len(parsed) == 0:
    raise RuntimeError("No cultivar filenames were parsed successfully.")

parsed["logical_image_id"] = (
    parsed["fruit_id"].astype(str)
    + "_d" + parsed["day"].astype(str)
    + "_v" + parsed["view_id"].astype(str)
)
parsed["extension_priority"] = parsed["extension"].map(extension_priority).fillna(99).astype(int)

dedup_index = (
    parsed.sort_values(["logical_image_id", "extension_priority", "image_path"])
    .drop_duplicates("logical_image_id", keep="first")
    .reset_index(drop=True)
)

# Complete Day 1–Day 5 fruit identities
fruit_day_matrix = (
    dedup_index.groupby(["fruit_id", "day"]).size().unstack(fill_value=0)
    .reindex(columns=VALID_DAYS, fill_value=0)
)
complete_ids = sorted(fruit_day_matrix.index[fruit_day_matrix.gt(0).all(axis=1)].tolist())

if len(complete_ids) < MIN_EVAL_FRUITS + MIN_PRIOR_FRUITS:
    raise RuntimeError(
        f"Only {len(complete_ids)} complete fruits were found; "
        f"need at least {MIN_EVAL_FRUITS + MIN_PRIOR_FRUITS}."
    )

complete_index = dedup_index[dedup_index.fruit_id.isin(complete_ids)].copy()

# Deterministic held-out evaluation split
rng = np.random.default_rng(RANDOM_SEED + 1000)
shuffled_ids = np.array(complete_ids, dtype=object)
rng.shuffle(shuffled_ids)

n_eval = int(round(len(complete_ids) * EVAL_FRACTION))
n_eval = max(MIN_EVAL_FRUITS, n_eval)
n_eval = min(MAX_EVAL_FRUITS, n_eval)
n_eval = min(n_eval, len(complete_ids) - MIN_PRIOR_FRUITS)

eval_ids = sorted(shuffled_ids[:n_eval].tolist())
prior_ids = sorted(shuffled_ids[n_eval:].tolist())

if len(prior_ids) < MIN_PRIOR_FRUITS or len(eval_ids) < MIN_EVAL_FRUITS:
    raise RuntimeError("Fruit-level split does not satisfy the minimum cohort sizes.")

# Split prior fruits again for phenotype-surrogate validation.
rng_val = np.random.default_rng(RANDOM_SEED + 1100)
prior_array = np.array(prior_ids, dtype=object)
rng_val.shuffle(prior_array)
n_prior_val = max(4, int(round(len(prior_ids) * PRIOR_VAL_FRACTION)))
n_prior_val = min(n_prior_val, len(prior_ids) - 6)
prior_val_ids = sorted(prior_array[:n_prior_val].tolist())
prior_train_ids = sorted(prior_array[n_prior_val:].tolist())

role_map = {fruit_id: "prior_train" for fruit_id in prior_train_ids}
role_map.update({fruit_id: "prior_val" for fruit_id in prior_val_ids})
role_map.update({fruit_id: "evaluation" for fruit_id in eval_ids})
complete_index["role"] = complete_index["fruit_id"].map(role_map)

# Compute sharpness once. This is used both to select phenotype-label views
# and to choose one deterministic source image per evaluation fruit/day.
SHARP_CACHE = CACHE_DIR / f"{CULTIVAR}_source_sharpness.csv"
if SHARP_CACHE.exists():
    _sc = pd.read_csv(SHARP_CACHE).set_index("image_path").source_sharpness
    complete_index["source_sharpness"] = complete_index["image_path"].map(_sc)
    _miss = complete_index["source_sharpness"].isna()
    if _miss.any():
        complete_index.loc[_miss, "source_sharpness"] = complete_index.loc[_miss, "image_path"].map(quick_sharpness)
    print("Loaded cached source sharpness:", SHARP_CACHE)
else:
    print("Computing source sharpness for deduplicated complete-fruit images ...")
    complete_index["source_sharpness"] = complete_index["image_path"].map(quick_sharpness)
    complete_index[["image_path", "source_sharpness"]].to_csv(SHARP_CACHE, index=False)

# Use the sharpest limited number of views per fruit/day for phenotype extraction.
phenotype_index = (
    complete_index.sort_values(
        ["fruit_id", "day", "source_sharpness"],
        ascending=[True, True, False],
    )
    .groupby(["fruit_id", "day"], as_index=False, group_keys=False)
    .head(MAX_VIEWS_PER_FRUIT_DAY_FOR_PHENO)
    .reset_index(drop=True)
)

# Evaluation generation uses one sharpest source per held-out fruit/day.
eval_sources = (
    complete_index[complete_index.role == "evaluation"]
    .sort_values(["fruit_id", "day", "source_sharpness"], ascending=[True, True, False])
    .groupby(["fruit_id", "day"], as_index=False)
    .first()
    .sort_values(["fruit_id", "day"])
    .reset_index(drop=True)
)

# Final completeness checks
source_check = eval_sources.groupby("fruit_id")["day"].nunique()
valid_eval_ids = sorted(source_check[source_check == N_DAYS].index.tolist())
eval_sources = eval_sources[eval_sources.fruit_id.isin(valid_eval_ids)].copy()
eval_ids = valid_eval_ids

if len(eval_ids) < MIN_EVAL_FRUITS:
    raise RuntimeError(f"Only {len(eval_ids)} complete held-out evaluation fruits remain.")

# Save all audit artifacts
raw_index.to_csv(REPORT_DIR / f"{CULTIVAR}_raw_index_all_formats.csv", index=False)
failed.to_csv(REPORT_DIR / f"{CULTIVAR}_filename_parse_failures.csv", index=False)
dedup_index.to_csv(REPORT_DIR / f"{CULTIVAR}_deduplicated_index.csv", index=False)
complete_index.to_csv(REPORT_DIR / f"{CULTIVAR}_complete_fruit_index_with_roles.csv", index=False)
phenotype_index.to_csv(REPORT_DIR / f"{CULTIVAR}_phenotype_extraction_index.csv", index=False)
eval_sources.to_csv(REPORT_DIR / f"{CULTIVAR}_heldout_generation_sources.csv", index=False)

pd.DataFrame({"fruit_id": prior_train_ids}).to_csv(REPORT_DIR / f"{CULTIVAR}_prior_train_fruits.csv", index=False)
pd.DataFrame({"fruit_id": prior_val_ids}).to_csv(REPORT_DIR / f"{CULTIVAR}_prior_val_fruits.csv", index=False)
pd.DataFrame({"fruit_id": eval_ids}).to_csv(REPORT_DIR / f"{CULTIVAR}_heldout_eval_fruits.csv", index=False)

print("=" * 80)
print("POOVAN DATA AUDIT")
print("=" * 80)
print("Raw files:", len(raw_index))
print("Parsed files:", len(parsed))
print("Logical images after HEIC/JPG deduplication:", len(dedup_index))
print("Complete Day 1–Day 5 fruits:", len(complete_ids))
print("Prior-train fruits:", len(prior_train_ids))
print("Prior-validation fruits:", len(prior_val_ids))
print("Held-out evaluation fruits:", len(eval_ids))
print("Phenotype images selected:", len(phenotype_index))
print("Generation source images:", len(eval_sources))
print("\nLogical images by day:")
print(dedup_index.groupby("day").size().reindex(VALID_DAYS, fill_value=0))
print("\nUnique fruits by day:")
print(dedup_index.groupby("day")["fruit_id"].nunique().reindex(VALID_DAYS, fill_value=0))
print("\nHeld-out evaluation IDs:")
print(eval_ids)

if ARGS.stop_after == "index":
    raise SystemExit("Stopped after stage: index")

# CELL 3 — CLASSICAL PEEL PHENOTYPE EXTRACTION WITH RESUME
# Reference PGL/PB labels are computed from real images.

PHENO_CACHE = CACHE_DIR / f"{CULTIVAR}_classical_phenotypes.csv"
PHENO_ERROR_CSV = REPORT_DIR / f"{CULTIVAR}_classical_phenotype_errors.csv"


def largest_reasonable_components(mask):
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    height, width = mask.shape
    output = np.zeros_like(mask, dtype=np.uint8)
    minimum_area = max(150, int(0.002 * height * width))
    maximum_area = int(0.92 * height * width)

    for index in range(1, count):
        area = stats[index, cv2.CC_STAT_AREA]
        center_x, center_y = centroids[index]
        central = (
            0.02 * width <= center_x <= 0.98 * width
            and 0.02 * height <= center_y <= 0.98 * height
        )
        if minimum_area <= area <= maximum_area and central:
            output[labels == index] = 1
    return output.astype(bool)


def fallback_colour_mask(rgb):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

    hue = hsv[..., 0].astype(np.float32)
    saturation = hsv[..., 1].astype(np.float32)
    value = hsv[..., 2].astype(np.float32)
    lab_b = lab[..., 2].astype(np.float32)

    candidate = (
        (hue >= 2) & (hue <= 105)
        & ((saturation >= 18) | (lab_b >= 130))
        & (value >= 18)
    ).astype(np.uint8)

    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    return largest_reasonable_components(candidate)


mask_model = None
BANANA_CLASS_INDEX = None

if USE_MASKRCNN:
    print("Loading pretrained Mask R-CNN banana segmenter ...")
    mask_weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    BANANA_CLASS_INDEX = mask_weights.meta["categories"].index("banana")
    mask_model = maskrcnn_resnet50_fpn_v2(weights=mask_weights).to(DEVICE).eval()
    mask_model.requires_grad_(False)
    print("COCO banana class index:", BANANA_CLASS_INDEX)


def pretrained_banana_mask(rgb):
    original_height, original_width = rgb.shape[:2]

    if not USE_MASKRCNN or mask_model is None:
        return fallback_colour_mask(rgb), "fallback_colour", 0.0

    resized = rgb
    scale = 1.0
    if max(original_height, original_width) > MASK_MAX_DIM:
        scale = MASK_MAX_DIM / max(original_height, original_width)
        resized = cv2.resize(
            rgb,
            (max(1, int(original_width * scale)), max(1, int(original_height * scale))),
            interpolation=cv2.INTER_AREA,
        )

    tensor = torch.from_numpy(resized.copy()).permute(2, 0, 1).float() / 255.0
    with torch.no_grad():
        prediction = mask_model([tensor.to(DEVICE)])[0]

    labels = prediction["labels"].detach().cpu().numpy()
    scores = prediction["scores"].detach().cpu().numpy()
    masks = prediction["masks"].detach().cpu().numpy()[:, 0]
    selected = (labels == BANANA_CLASS_INDEX) & (scores >= MASK_SCORE_THRESHOLD)

    if selected.any():
        combined = np.max(masks[selected], axis=0) >= 0.50
        best_score = float(scores[selected].max())
        source = "maskrcnn"
    else:
        combined = fallback_colour_mask(resized)
        banana_scores = scores[labels == BANANA_CLASS_INDEX]
        best_score = float(banana_scores.max()) if len(banana_scores) else 0.0
        source = "fallback_colour"

    combined = largest_reasonable_components(combined)
    if scale != 1.0:
        combined = cv2.resize(
            combined.astype(np.uint8),
            (original_width, original_height),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

    if combined.sum() < 150:
        combined = fallback_colour_mask(rgb)
        source = "fallback_colour"

    return combined.astype(bool), source, best_score


def sigmoid_np(value):
    return 1.0 / (1.0 + np.exp(-np.clip(value, -30, 30)))


def extract_visual_phenotypes(path):
    rgb = load_rgb(path, max_dim=640)
    mask, mask_source, detection_score = pretrained_banana_mask(rgb)

    if mask.sum() < 150:
        raise ValueError("Banana ROI too small")

    kernel_size = max(3, int(round(min(mask.shape) * 0.012)))
    if kernel_size % 2 == 0:
        kernel_size += 1

    inner_mask = cv2.erode(
        mask.astype(np.uint8),
        np.ones((kernel_size, kernel_size), np.uint8),
        iterations=1,
    ).astype(bool)
    if inner_mask.sum() < 100:
        inner_mask = mask.copy()

    rgb_float = rgb.astype(np.float32) / 255.0
    red, green, blue = rgb_float[..., 0], rgb_float[..., 1], rgb_float[..., 2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    hue = hsv[..., 0]
    saturation = hsv[..., 1] / 255.0
    value = hsv[..., 2] / 255.0
    lightness = lab[..., 0] / 255.0

    excess_green = 2.0 * green - red - blue
    exg_probability = sigmoid_np((excess_green - 0.02) / 0.10)
    green_hue_probability = np.exp(-0.5 * ((hue - 58.0) / 18.0) ** 2)
    chroma_support = sigmoid_np((saturation - 0.14) / 0.06)
    visible_green_probability = (
        0.60 * exg_probability
        + 0.40 * green_hue_probability * chroma_support
    )
    visible_greenness = float(np.mean(visible_green_probability[inner_mask]))
    pgl = float(np.clip(1.0 - visible_greenness, 0.0, 1.0))

    warm_brown_hue = np.exp(-0.5 * ((hue - 13.0) / 10.0) ** 2)
    warm_brown = (
        warm_brown_hue
        * sigmoid_np((saturation - 0.20) / 0.07)
        * sigmoid_np((0.86 - value) / 0.08)
    )
    local_baseline = cv2.GaussianBlur(lightness, (0, 0), sigmaX=7, sigmaY=7)
    local_darkening = sigmoid_np(((local_baseline - lightness) - 0.025) / 0.020)
    global_darkness = sigmoid_np((0.52 - value) / 0.075)
    not_green = np.clip(1.0 - visible_green_probability, 0.0, 1.0)
    dark_overripe = global_darkness * (0.40 + 0.60 * not_green)
    browning_probability = np.maximum(
        warm_brown * np.maximum(0.45, local_darkening),
        dark_overripe,
    )

    brown_fraction = float(
        np.mean((browning_probability[inner_mask] >= 0.35).astype(np.float32))
    )
    brown_strength = float(np.mean(browning_probability[inner_mask]))
    pb = float(np.clip(0.55 * brown_fraction + 0.45 * brown_strength, 0.0, 1.0))

    return {
        "PGL": pgl,
        "PB": pb,
        "visible_greenness": visible_greenness,
        "brown_fraction": brown_fraction,
        "brown_strength": brown_strength,
        "roi_fraction": float(mask.mean()),
        "mask_source": mask_source,
        "mask_score": detection_score,
    }


if REUSE_PHENOTYPE_TABLE and PHENO_CACHE.exists():
    existing_pheno = pd.read_csv(PHENO_CACHE)
else:
    existing_pheno = pd.DataFrame()

existing_paths = set(existing_pheno.image_path.astype(str)) if len(existing_pheno) else set()
pheno_rows = existing_pheno.to_dict("records") if len(existing_pheno) else []
error_rows = []

pending = phenotype_index[~phenotype_index.image_path.astype(str).isin(existing_paths)].copy()
print("Phenotype rows already cached:", len(existing_pheno))
print("Phenotype rows pending:", len(pending))

start_time = time.time()
for counter, (_, row) in enumerate(pending.iterrows(), start=1):
    try:
        result = extract_visual_phenotypes(row.image_path)
        pheno_rows.append({
            "image_path": row.image_path,
            "fruit_id": row.fruit_id,
            "day": int(row.day),
            "view_id": int(row.view_id),
            "role": row.role,
            "source_sharpness": float(row.source_sharpness),
            **result,
        })
    except Exception as exc:
        error_rows.append({
            "image_path": row.image_path,
            "fruit_id": row.fruit_id,
            "day": int(row.day),
            "error": repr(exc),
        })

    if counter % 20 == 0 or counter == len(pending):
        pd.DataFrame(pheno_rows).to_csv(PHENO_CACHE, index=False)
        if error_rows:
            pd.DataFrame(error_rows).to_csv(PHENO_ERROR_CSV, index=False)
        elapsed = (time.time() - start_time) / 60.0
        print(f"[{counter}/{len(pending)}] elapsed={elapsed:.1f} min")

pheno_df = pd.DataFrame(pheno_rows)
if len(pheno_df) == 0:
    raise RuntimeError("No valid phenotype rows were extracted.")

pheno_df["day"] = pd.to_numeric(pheno_df["day"], errors="raise").astype(int)
pheno_df = pheno_df[pheno_df.day.isin(VALID_DAYS)].copy()
pheno_df = pheno_df[pheno_df.roi_fraction.between(0.005, 0.95)].copy()
pheno_df.to_csv(PHENO_CACHE, index=False)

print("\nPhenotype rows retained:", len(pheno_df))
print("Rows by role and day:")
print(pheno_df.groupby(["role", "day"]).size().unstack(fill_value=0))
print("Mask source counts:")
print(pheno_df.mask_source.value_counts())
print("PGL/PB summary:")
print(pheno_df[["PGL", "PB"]].describe())

# Free segmentation model before training the phenotype surrogate.
if mask_model is not None:
    del mask_model
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

if ARGS.stop_after == "phenotypes":
    raise SystemExit("Stopped after stage: phenotypes")

# CELL 4 — TRAIN POOVAN EFFICIENTNET-B0 PHENOTYPE SURROGATE
# Only prior_train and prior_val fruits are used for fitting/tuning.
# Held-out evaluation fruits are used only for an external real-image MAE report.

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
PHENONET_CKPT = MODEL_DIR / f"{CULTIVAR}_efficientnet_phenotype_best.pt"
PHENONET_HISTORY = REPORT_DIR / f"{CULTIVAR}_phenotype_surrogate_history.csv"
PHENONET_EVAL = REPORT_DIR / f"{CULTIVAR}_phenotype_surrogate_evaluation.csv"


def image_tensor_01(path, size=224, horizontal_flip=False):
    rgb = load_rgb(path)
    image = Image.fromarray(rgb).resize((size, size), Image.Resampling.LANCZOS)
    if horizontal_flip and random.random() < 0.5:
        image = ImageOps.mirror(image)
    array = np.asarray(image).copy().astype(np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


class PhenotypeDataset(Dataset):
    def __init__(self, dataframe, training=False):
        self.df = dataframe.reset_index(drop=True)
        self.training = training

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        return {
            "image": image_tensor_01(
                row.image_path,
                size=224,
                horizontal_flip=self.training,
            ),
            "target": torch.tensor([row.PGL, row.PB], dtype=torch.float32),
            "fruit_id": str(row.fruit_id),
            "day": int(row.day),
            "path": str(row.image_path),
        }


class EfficientNetPhenotype(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.net = efficientnet_b0(weights=weights)
        in_features = self.net.classifier[1].in_features
        self.net.classifier = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(in_features, 2),
            nn.Sigmoid(),
        )
        self.register_buffer("mean", IMAGENET_MEAN)
        self.register_buffer("std", IMAGENET_STD)

    def forward(self, x01):
        return self.net((x01 - self.mean) / self.std)

    def feature_vector(self, x01):
        x = (x01 - self.mean) / self.std
        x = self.net.features(x)
        x = self.net.avgpool(x)
        return torch.flatten(x, 1)


def set_phenonet_stage(model, stage):
    for parameter in model.parameters():
        parameter.requires_grad = False

    for parameter in model.net.classifier.parameters():
        parameter.requires_grad = True

    if stage == "finetune":
        for block in list(model.net.features.children())[-2:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
    elif stage != "head":
        raise ValueError(stage)


def evaluate_phenonet(model, loader):
    model.eval()
    losses, true_all, pred_all, rows = [], [], [], []

    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(DEVICE, non_blocking=True)
            y = batch["target"].to(DEVICE, non_blocking=True)
            pred = model(x)
            losses.append(F.smooth_l1_loss(pred, y).item())
            true_all.append(y.cpu())
            pred_all.append(pred.cpu())

            for index in range(len(batch["path"])):
                rows.append({
                    "path": batch["path"][index],
                    "fruit_id": batch["fruit_id"][index],
                    "day": int(batch["day"][index]),
                    "true_PGL": float(y[index, 0].item()),
                    "true_PB": float(y[index, 1].item()),
                    "pred_PGL": float(pred[index, 0].item()),
                    "pred_PB": float(pred[index, 1].item()),
                })

    y = torch.cat(true_all).numpy()
    p = torch.cat(pred_all).numpy()
    metrics = {
        "loss": float(np.mean(losses)),
        "PGL_MAE": float(np.mean(np.abs(y[:, 0] - p[:, 0]))),
        "PB_MAE": float(np.mean(np.abs(y[:, 1] - p[:, 1]))),
        "mean_MAE": float(np.mean(np.abs(y - p))),
    }
    return metrics, pd.DataFrame(rows)


train_pheno = pheno_df[pheno_df.role == "prior_train"].copy()
val_pheno = pheno_df[pheno_df.role == "prior_val"].copy()
eval_real_pheno = pheno_df[pheno_df.role == "evaluation"].copy()

if min(len(train_pheno), len(val_pheno), len(eval_real_pheno)) == 0:
    raise RuntimeError("One of the phenotype train/val/evaluation partitions is empty.")

train_loader = DataLoader(
    PhenotypeDataset(train_pheno, training=True),
    batch_size=PHENO_BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=USE_AMP,
)
val_loader = DataLoader(
    PhenotypeDataset(val_pheno, training=False),
    batch_size=PHENO_BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=USE_AMP,
)
eval_loader = DataLoader(
    PhenotypeDataset(eval_real_pheno, training=False),
    batch_size=PHENO_BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=USE_AMP,
)

if REUSE_PHENONET and PHENONET_CKPT.exists():
    phenonet = EfficientNetPhenotype(pretrained=False).to(DEVICE)
    phenonet.load_state_dict(torch.load(PHENONET_CKPT, map_location=DEVICE))
    print("Loaded cached phenotype surrogate:", PHENONET_CKPT)
else:
    phenonet = EfficientNetPhenotype(pretrained=os.environ.get("BIOPHEN_TEST_NO_DOWNLOAD") is None).to(DEVICE)
    history = []
    best_val = float("inf")
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    global_epoch = 0

    phases = [
        ("head", PHENO_HEAD_EPOCHS, LR_PHENO_HEAD),
        ("finetune", PHENO_FINETUNE_EPOCHS, LR_PHENO_FINETUNE),
    ]

    for stage, n_epochs, learning_rate in phases:
        set_phenonet_stage(phenonet, stage)
        optimizer = torch.optim.AdamW(
            [p for p in phenonet.parameters() if p.requires_grad],
            lr=learning_rate,
            weight_decay=WEIGHT_DECAY,
        )

        for _ in range(n_epochs):
            global_epoch += 1
            phenonet.train()
            train_losses = []

            for batch in train_loader:
                x = batch["image"].to(DEVICE, non_blocking=True)
                y = batch["target"].to(DEVICE, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=USE_AMP):
                    pred = phenonet(x)
                    loss = F.smooth_l1_loss(pred, y)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                train_losses.append(float(loss.item()))

            val_metrics, _ = evaluate_phenonet(phenonet, val_loader)
            record = {
                "epoch": global_epoch,
                "stage": stage,
                "train_loss": float(np.mean(train_losses)),
                "val_loss": val_metrics["loss"],
                "val_PGL_MAE": val_metrics["PGL_MAE"],
                "val_PB_MAE": val_metrics["PB_MAE"],
                "val_mean_MAE": val_metrics["mean_MAE"],
            }
            history.append(record)
            print(record)

            if val_metrics["loss"] < best_val:
                best_val = val_metrics["loss"]
                torch.save(phenonet.state_dict(), PHENONET_CKPT)

    pd.DataFrame(history).to_csv(PHENONET_HISTORY, index=False)
    phenonet.load_state_dict(torch.load(PHENONET_CKPT, map_location=DEVICE))

# Validation and held-out real evaluation
val_metrics, val_predictions = evaluate_phenonet(phenonet, val_loader)
eval_metrics, eval_predictions = evaluate_phenonet(phenonet, eval_loader)

train_mean = train_pheno[["PGL", "PB"]].mean().to_numpy()
val_values = val_pheno[["PGL", "PB"]].to_numpy()
naive_pgl = float(np.mean(np.abs(val_values[:, 0] - train_mean[0])))
naive_pb = float(np.mean(np.abs(val_values[:, 1] - train_mean[1])))
naive_mean = float(np.mean(np.abs(val_values - train_mean.reshape(1, 2))))

summary = pd.DataFrame([
    {
        "partition": "prior_validation",
        **val_metrics,
        "naive_PGL_MAE": naive_pgl,
        "naive_PB_MAE": naive_pb,
        "naive_mean_MAE": naive_mean,
    },
    {
        "partition": "heldout_evaluation_real",
        **eval_metrics,
        "naive_PGL_MAE": np.nan,
        "naive_PB_MAE": np.nan,
        "naive_mean_MAE": np.nan,
    },
])
summary.to_csv(PHENONET_EVAL, index=False)
val_predictions.to_csv(REPORT_DIR / f"{CULTIVAR}_phenonet_prior_val_predictions.csv", index=False)
eval_predictions.to_csv(REPORT_DIR / f"{CULTIVAR}_phenonet_heldout_real_predictions.csv", index=False)

print("\nPhenotype surrogate summary:")
display(summary)

if val_metrics["mean_MAE"] >= naive_mean:
    raise RuntimeError(
        "The phenotype surrogate did not beat the naive validation baseline. "
        "Do not continue to candidate generation until this is corrected."
    )

phenonet.eval().requires_grad_(False)
print("Phenotype surrogate accepted.")

if ARGS.stop_after == "estimator":
    raise SystemExit("Stopped after stage: estimator")

# CELL 5 — FIT POOVAN-SPECIFIC DAY 1–DAY 5 BIOLOGICAL PRIOR
# Prior fitting uses only prior_train + prior_val fruits, never held-out evaluation fruits.

prior_pheno = pheno_df[pheno_df.role.isin(["prior_train", "prior_val"])].copy()
prior_pheno["s"] = (prior_pheno["day"] - 1) * DELTA_S

# Robust per-fruit/day aggregation prevents fruits with more views from dominating.
fruit_day = (
    prior_pheno.groupby(["fruit_id", "day"], as_index=False)
    .agg(PGL=("PGL", "median"), PB=("PB", "median"))
)
fruit_day["s"] = (fruit_day["day"] - 1) * DELTA_S

day_summary = (
    fruit_day.groupby("day", as_index=False)
    .agg(PGL=("PGL", "median"), PB=("PB", "median"))
)
day_summary["s"] = (day_summary["day"] - 1) * DELTA_S

if day_summary.day.astype(int).tolist() != VALID_DAYS:
    raise RuntimeError(f"Prior summary does not contain exactly Day 1–Day 5: {day_summary.day.tolist()}")


def anchored_logistic_state(s, rate, midpoint):
    s = np.asarray(s, dtype=np.float64)
    sig = expit(float(rate) * (s - float(midpoint)))
    sig0 = expit(float(rate) * (0.0 - float(midpoint)))
    sig1 = expit(float(rate) * (1.0 - float(midpoint)))
    denominator = max(sig1 - sig0, 1e-8)
    return np.clip((sig - sig0) / denominator, 0.0, 1.0)


def anchored_logistic_rate(s, rate, midpoint):
    s = np.asarray(s, dtype=np.float64)
    sig = expit(float(rate) * (s - float(midpoint)))
    sig0 = expit(float(rate) * (0.0 - float(midpoint)))
    sig1 = expit(float(rate) * (1.0 - float(midpoint)))
    denominator = max(sig1 - sig0, 1e-8)
    return np.clip(float(rate) * sig * (1.0 - sig) / denominator, 0.0, None)


def prepare_monotone_normalized_targets(s, raw_values):
    s = np.asarray(s, dtype=np.float64)
    raw_values = np.asarray(raw_values, dtype=np.float64)
    isotonic = IsotonicRegression(increasing=True, out_of_bounds="clip")
    monotone = isotonic.fit_transform(s, raw_values)
    lower = float(monotone[0])
    upper = float(monotone[-1])

    if upper - lower < 0.03:
        raise RuntimeError(
            "Phenotype has insufficient Day-1-to-Day-5 increase for kinetic fitting."
        )

    normalized = np.clip((monotone - lower) / (upper - lower), 0.0, 1.0)
    normalized[0] = 0.0
    normalized[-1] = 1.0
    return monotone, normalized, lower, upper


def fit_anchored_logistic(s, normalized_values):
    result = least_squares(
        lambda parameters: anchored_logistic_state(
            s, parameters[0], parameters[1]
        ) - np.asarray(normalized_values, dtype=np.float64),
        x0=np.array([5.0, 0.50], dtype=np.float64),
        bounds=(np.array([0.5, 0.05]), np.array([25.0, 0.95])),
        loss="soft_l1",
        f_scale=0.04,
        max_nfev=20000,
    )
    if not result.success:
        raise RuntimeError(f"Anchored logistic fit failed: {result.message}")
    return float(result.x[0]), float(result.x[1])


s_days = day_summary.s.to_numpy(float)
pgl_monotone, pgl_normalized, PGL_RAW_LOW, PGL_RAW_HIGH = prepare_monotone_normalized_targets(
    s_days, day_summary.PGL.to_numpy(float)
)
pb_monotone, pb_normalized, PB_RAW_LOW, PB_RAW_HIGH = prepare_monotone_normalized_targets(
    s_days, day_summary.PB.to_numpy(float)
)

PGL_RATE_PARAMETER, PGL_MIDPOINT = fit_anchored_logistic(s_days, pgl_normalized)
PB_RATE_PARAMETER, PB_MIDPOINT = fit_anchored_logistic(s_days, pb_normalized)


def calibrate_raw_state(raw_pgl, raw_pb):
    pgl = np.clip(
        (np.asarray(raw_pgl) - PGL_RAW_LOW) / max(PGL_RAW_HIGH - PGL_RAW_LOW, 1e-8),
        0.0, 1.0,
    )
    pb = np.clip(
        (np.asarray(raw_pb) - PB_RAW_LOW) / max(PB_RAW_HIGH - PB_RAW_LOW, 1e-8),
        0.0, 1.0,
    )
    return np.stack([pgl, pb], axis=-1)


def prior_values_for_s(s_value):
    s_array = np.asarray(s_value, dtype=np.float64)
    state = np.stack([
        anchored_logistic_state(s_array, PGL_RATE_PARAMETER, PGL_MIDPOINT),
        anchored_logistic_state(s_array, PB_RATE_PARAMETER, PB_MIDPOINT),
    ], axis=-1)
    rate = np.stack([
        anchored_logistic_rate(s_array, PGL_RATE_PARAMETER, PGL_MIDPOINT),
        anchored_logistic_rate(s_array, PB_RATE_PARAMETER, PB_MIDPOINT),
    ], axis=-1)
    return state.astype(np.float32), rate.astype(np.float32)


# Fruit-level bootstrap uncertainty
s_grid = np.linspace(0.0, 1.0, 201)
rng_boot = np.random.default_rng(RANDOM_SEED + 8000)
bootstrap_states, bootstrap_rates = [], []
prior_fruit_ids = fruit_day.fruit_id.unique().tolist()

for _ in range(BOOTSTRAP_REPEATS):
    sampled_ids = rng_boot.choice(prior_fruit_ids, size=len(prior_fruit_ids), replace=True)
    pieces = []
    for replicate_index, fruit_id in enumerate(sampled_ids):
        piece = fruit_day[fruit_day.fruit_id == fruit_id].copy()
        piece["bootstrap_id"] = replicate_index
        pieces.append(piece)

    boot = pd.concat(pieces, ignore_index=True)
    boot_day = boot.groupby("day", as_index=False).agg(PGL=("PGL", "median"), PB=("PB", "median"))
    boot_s = (boot_day.day.to_numpy(float) - 1.0) * DELTA_S

    try:
        _, pgl_norm_b, _, _ = prepare_monotone_normalized_targets(boot_s, boot_day.PGL)
        _, pb_norm_b, _, _ = prepare_monotone_normalized_targets(boot_s, boot_day.PB)
        pgl_rate_b, pgl_mid_b = fit_anchored_logistic(boot_s, pgl_norm_b)
        pb_rate_b, pb_mid_b = fit_anchored_logistic(boot_s, pb_norm_b)

        bootstrap_states.append(np.stack([
            anchored_logistic_state(s_grid, pgl_rate_b, pgl_mid_b),
            anchored_logistic_state(s_grid, pb_rate_b, pb_mid_b),
        ], axis=1))
        bootstrap_rates.append(np.stack([
            anchored_logistic_rate(s_grid, pgl_rate_b, pgl_mid_b),
            anchored_logistic_rate(s_grid, pb_rate_b, pb_mid_b),
        ], axis=1))
    except Exception:
        continue

if len(bootstrap_states) < max(30, BOOTSTRAP_REPEATS // 3):
    raise RuntimeError("Too few successful bootstrap kinetic fits.")

bootstrap_states = np.stack(bootstrap_states)
bootstrap_rates = np.stack(bootstrap_rates)
state_low, state_high = np.percentile(bootstrap_states, [2.5, 97.5], axis=0)
rate_low, rate_high = np.percentile(bootstrap_rates, [2.5, 97.5], axis=0)

phi_state, phi_rate = prior_values_for_s(s_grid)
prior_curve = pd.DataFrame({
    "s": s_grid,
    "day_continuous": 1.0 + 4.0 * s_grid,
    "Phi_PGL": phi_state[:, 0],
    "Phi_PB": phi_state[:, 1],
    "PhiPrime_PGL": phi_rate[:, 0],
    "PhiPrime_PB": phi_rate[:, 1],
    "Phi_PGL_CI_low": state_low[:, 0],
    "Phi_PGL_CI_high": state_high[:, 0],
    "Phi_PB_CI_low": state_low[:, 1],
    "Phi_PB_CI_high": state_high[:, 1],
    "PhiPrime_PGL_CI_low": rate_low[:, 0],
    "PhiPrime_PGL_CI_high": rate_high[:, 0],
    "PhiPrime_PB_CI_low": rate_low[:, 1],
    "PhiPrime_PB_CI_high": rate_high[:, 1],
})
prior_curve.to_csv(REPORT_DIR / f"{CULTIVAR}_anchored_logistic_Phi_and_PhiPrime.csv", index=False)

day_summary["PGL_monotone_raw"] = pgl_monotone
day_summary["PB_monotone_raw"] = pb_monotone
day_summary["PGL_calibrated"] = pgl_normalized
day_summary["PB_calibrated"] = pb_normalized
day_summary.to_csv(REPORT_DIR / f"{CULTIVAR}_real_daywise_calibration.csv", index=False)

fit_parameters = {
    "cultivar": CULTIVAR,
    "PGL": {
        "rate": PGL_RATE_PARAMETER,
        "midpoint": PGL_MIDPOINT,
        "raw_low": PGL_RAW_LOW,
        "raw_high": PGL_RAW_HIGH,
    },
    "PB": {
        "rate": PB_RATE_PARAMETER,
        "midpoint": PB_MIDPOINT,
        "raw_low": PB_RAW_LOW,
        "raw_high": PB_RAW_HIGH,
    },
    "semantic_anchors": {"day1": 0.0, "day5": 1.0},
    "successful_bootstraps": int(len(bootstrap_states)),
    "prior_fruits": len(prior_fruit_ids),
    "heldout_eval_fruits": len(eval_ids),
}
(REPORT_DIR / f"{CULTIVAR}_kinetic_fit_parameters.json").write_text(
    json.dumps(fit_parameters, indent=2), encoding="utf-8"
)

# Real prior day-specific ranges, calculated at fruit-day level
calibrated_fruit_day = calibrate_raw_state(fruit_day.PGL.to_numpy(), fruit_day.PB.to_numpy())
fruit_day["PGL_calibrated"] = calibrated_fruit_day[:, 0]
fruit_day["PB_calibrated"] = calibrated_fruit_day[:, 1]

day_ranges = (
    fruit_day.groupby("day", as_index=False)
    .agg(
        PGL_low=("PGL_calibrated", lambda x: float(np.quantile(x, 0.25))),
        PGL_mid=("PGL_calibrated", "median"),
        PGL_high=("PGL_calibrated", lambda x: float(np.quantile(x, 0.75))),
        PB_low=("PB_calibrated", lambda x: float(np.quantile(x, 0.25))),
        PB_mid=("PB_calibrated", "median"),
        PB_high=("PB_calibrated", lambda x: float(np.quantile(x, 0.75))),
        n_fruits=("fruit_id", "nunique"),
    )
)

day_ranges.loc[day_ranges.day == 1, ["PGL_low", "PB_low"]] = 0.0
day_ranges.loc[day_ranges.day == 5, ["PGL_high", "PB_high"]] = 1.0

target_rows = []
for day in VALID_DAYS:
    state, rate = prior_values_for_s(DAY_TO_S[day])
    state = np.asarray(state).reshape(-1)
    rate = np.asarray(rate).reshape(-1)
    target_rows.append({
        "day": day,
        "s": DAY_TO_S[day],
        "target_PGL": float(state[0]),
        "target_PB": float(state[1]),
        "target_rate_PGL": float(rate[0]),
        "target_rate_PB": float(rate[1]),
    })

stage_targets = pd.DataFrame(target_rows).merge(day_ranges, on="day", how="left")
stage_targets["target_delta_PGL"] = stage_targets.target_PGL.diff()
stage_targets["target_delta_PB"] = stage_targets.target_PB.diff()

day_ranges.to_csv(REPORT_DIR / f"{CULTIVAR}_real_day_phenotype_ranges.csv", index=False)
stage_targets.to_csv(REPORT_DIR / f"{CULTIVAR}_stage_state_and_interval_targets.csv", index=False)
fruit_day.to_csv(REPORT_DIR / f"{CULTIVAR}_prior_fruit_day_phenotypes.csv", index=False)

# Prior figure
fig, axes = plt.subplots(2, 1, figsize=(10, 9))
axes[0].plot(1 + 4 * s_grid, phi_state[:, 0], label="Phi PGL")
axes[0].plot(1 + 4 * s_grid, phi_state[:, 1], label="Phi PB")
axes[0].fill_between(1 + 4 * s_grid, state_low[:, 0], state_high[:, 0], alpha=0.18)
axes[0].fill_between(1 + 4 * s_grid, state_low[:, 1], state_high[:, 1], alpha=0.18)
axes[0].scatter(day_summary.day, pgl_normalized, label="Real PGL median")
axes[0].scatter(day_summary.day, pb_normalized, label="Real PB median")
axes[0].set_ylabel("Relative phenotype state")
axes[0].set_title(f"{CULTIVAR} biological prior: Day 1–Day 5")
axes[0].grid(alpha=0.3)
axes[0].legend()

axes[1].plot(1 + 4 * s_grid, phi_rate[:, 0], label="PhiPrime PGL")
axes[1].plot(1 + 4 * s_grid, phi_rate[:, 1], label="PhiPrime PB")
axes[1].fill_between(1 + 4 * s_grid, rate_low[:, 0], rate_high[:, 0], alpha=0.18)
axes[1].fill_between(1 + 4 * s_grid, rate_low[:, 1], rate_high[:, 1], alpha=0.18)
axes[1].set_xlabel("Day")
axes[1].set_ylabel("Relative phenotype rate")
axes[1].grid(alpha=0.3)
axes[1].legend()
plt.tight_layout()
plt.savefig(FIGURE_DIR / f"{CULTIVAR}_prior_state_and_kinetic_curves.png", dpi=220, bbox_inches="tight")
plt.close("all")

print("Day summary:")
display(day_summary[["day", "PGL", "PB", "PGL_calibrated", "PB_calibrated"]])
print("Day ranges:")
display(day_ranges)
print("Stage targets:")
display(stage_targets[["day", "target_PGL", "target_PB", "target_delta_PGL", "target_delta_PB"]])
print("Kinetic parameters:", fit_parameters)

if ARGS.stop_after == "prior":
    raise SystemExit("Stopped after stage: prior")

# CELL 6 — LOAD FROZEN POOVAN PHENOTYPE SCORER AND STABLE DIFFUSION IMG2IMG

# Reload the trained phenotype model on CPU so Stable Diffusion retains GPU memory.
if "phenonet" in globals():
    del phenonet
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

phenonet = EfficientNetPhenotype(pretrained=False).to(SCORE_DEVICE)
phenonet.load_state_dict(torch.load(PHENONET_CKPT, map_location=SCORE_DEVICE))
phenonet.eval().requires_grad_(False)


def pil_to_tensor(image):
    image = image.convert("RGB").resize((224, 224), Image.Resampling.LANCZOS)
    array = np.asarray(image).astype(np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def image_sharpness(image):
    gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def image_intensity(image):
    return float(np.asarray(image.convert("RGB"), dtype=np.float32).mean())


def distance_to_interval(value, low, high):
    value = float(value)
    if value < float(low):
        return float(low) - value
    if value > float(high):
        return value - float(high)
    return 0.0


def get_day_range(target_day):
    row = day_ranges[day_ranges.day == int(target_day)]
    if len(row) != 1:
        raise RuntimeError(f"Missing phenotype range for day {target_day}")
    return row.iloc[0]


def score_generated_image(image, source_image, target_day):
    x = pil_to_tensor(image).to(SCORE_DEVICE)
    xs = pil_to_tensor(source_image).to(SCORE_DEVICE)

    with torch.no_grad():
        raw_pred = phenonet(x).cpu().numpy()[0]
        generated_feature = F.normalize(phenonet.feature_vector(x), dim=1)
        source_feature = F.normalize(phenonet.feature_vector(xs), dim=1)
        source_similarity = float((generated_feature * source_feature).sum(dim=1).item())

    calibrated_pred = calibrate_raw_state(raw_pred[0], raw_pred[1]).reshape(-1)
    target_state, _ = prior_values_for_s(DAY_TO_S[int(target_day)])
    target_state = np.asarray(target_state).reshape(-1)
    range_row = get_day_range(target_day)

    sharpness = image_sharpness(image)
    intensity = image_intensity(image)
    point_state_error = float(np.mean(np.abs(calibrated_pred - target_state)))

    pgl_range_error = distance_to_interval(
        calibrated_pred[0], range_row.PGL_low, range_row.PGL_high
    )
    pb_range_error = distance_to_interval(
        calibrated_pred[1], range_row.PB_low, range_row.PB_high
    )
    range_state_error = float((pgl_range_error + pb_range_error) / 2.0)

    hard_reject = bool(
        sharpness < MIN_SHARPNESS
        or intensity < MIN_MEAN_INTENSITY
        or intensity > MAX_MEAN_INTENSITY
    )

    return {
        "raw_pred_PGL": float(raw_pred[0]),
        "raw_pred_PB": float(raw_pred[1]),
        "pred_PGL": float(calibrated_pred[0]),
        "pred_PB": float(calibrated_pred[1]),
        "target_PGL": float(target_state[0]),
        "target_PB": float(target_state[1]),
        "PGL_low": float(range_row.PGL_low),
        "PGL_high": float(range_row.PGL_high),
        "PB_low": float(range_row.PB_low),
        "PB_high": float(range_row.PB_high),
        "point_state_error": point_state_error,
        "range_state_error": range_state_error,
        "sharpness": sharpness,
        "mean_intensity": intensity,
        "source_similarity": source_similarity,
        "hard_reject": int(hard_reject),
    }


print("Loading frozen Stable Diffusion img2img backbone:", SD_MODEL_ID)
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    SD_MODEL_ID,
    torch_dtype=PIPE_DTYPE,
    use_safetensors=True,
)
pipe.safety_checker = None
pipe.requires_safety_checker = False
pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config,
    algorithm_type="dpmsolver++",
    solver_order=2,
)

if DEVICE.type == "cuda":
    total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    if total_vram < 12:
        pipe.enable_model_cpu_offload()
        print("Low-VRAM CPU offload enabled.")
    else:
        pipe = pipe.to(DEVICE)
else:
    pipe = pipe.to(DEVICE)

pipe.enable_attention_slicing()
pipe.enable_vae_slicing()
try:
    pipe.enable_xformers_memory_efficient_attention()
    print("xFormers enabled.")
except Exception:
    print("xFormers unavailable; standard attention will be used.")

STAGE_PHRASES = {
    1: "fully green unripe banana peel, hard fresh peel, no brown spots",
    2: "green banana beginning to ripen, slight yellow tint, almost no brown spots",
    3: "yellow-green partly ripe banana peel, a few tiny natural brown speckles",
    4: "ripe yellow banana peel, visible scattered natural brown speckles",
    5: "very ripe yellow-brown banana peel, many natural brown spots and brown patches",
}

POSITIVE_TEMPLATE = (
    f"a sharp high-resolution realistic agricultural dataset photograph of a {CULTIVAR} banana, "
    "{stage_phrase}, natural banana anatomy, detailed peel texture, realistic natural lighting, "
    "banana resting on a light grey fabric background, DSLR photograph, sharp focus"
)

NEGATIVE_PROMPT = (
    "blurry, out of focus, low resolution, black image, melted banana, deformed banana, "
    "malformed fruit, extra fruit, duplicated fruit, cut open banana, peeled banana, "
    "rotten liquid, cartoon, illustration, painting, plastic, CGI, text, watermark, logo, "
    "extreme saturation, unrealistic colors"
)

print("Phenotype scorer and img2img pipeline ready.")

# CELL 7 — GENERATE EIGHT SAME-DAY CANDIDATE SEQUENCES PER HELD-OUT FRUIT


def load_and_square_image(path, size=512):
    image = Image.open(path).convert("RGB")
    image = ImageOps.exif_transpose(image)
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    image = image.crop((left, top, left + side, top + side))
    return image.resize((size, size), Image.Resampling.LANCZOS)


complete_sources = eval_sources[eval_sources.fruit_id.isin(eval_ids)].copy()
complete_sources = complete_sources.sort_values(["fruit_id", "day"]).reset_index(drop=True)
complete_ids = sorted(complete_sources.fruit_id.unique().tolist())

check = complete_sources.groupby("fruit_id")["day"].nunique()
complete_ids = sorted(check[check == N_DAYS].index.tolist())
if ARGS.limit_fruits and ARGS.limit_fruits > 0:
    complete_ids = complete_ids[:ARGS.limit_fruits]
    print("PILOT: limited to", len(complete_ids), "held-out fruits:", complete_ids)
complete_sources = complete_sources[complete_sources.fruit_id.isin(complete_ids)].copy()

if len(complete_ids) < min(MIN_EVAL_FRUITS, ARGS.limit_fruits or MIN_EVAL_FRUITS):
    raise RuntimeError(f"Only {len(complete_ids)} complete held-out fruits remain.")

complete_sources.to_csv(REPORT_DIR / f"{CULTIVAR}_complete_heldout_sources.csv", index=False)
print("Held-out fruits used for candidate generation:", len(complete_ids))
print("Expected generated images:", len(complete_ids) * SEQUENCES_PER_FRUIT * N_DAYS)

CANDIDATE_CSV = REPORT_DIR / f"{CULTIVAR}_all_sequence_candidate_images_{ARGS.tag}.csv"
ERROR_CSV = REPORT_DIR / f"{CULTIVAR}_generation_errors_{ARGS.tag}.csv"
SIGNATURE_JSON = REPORT_DIR / f"{CULTIVAR}_generation_signature_{ARGS.tag}.json"

current_signature = {
    "cultivar": CULTIVAR,
    "eval_ids": complete_ids,
    "valid_days": VALID_DAYS,
    "sequences_per_fruit": SEQUENCES_PER_FRUIT,
    "sd_model_id": SD_MODEL_ID,
    "guidance_scale": GUIDANCE_SCALE,
    "num_inference_steps": NUM_INFERENCE_STEPS,
    "strength_by_day": STRENGTH_BY_DAY,
    "PGL_rate": PGL_RATE_PARAMETER,
    "PGL_midpoint": PGL_MIDPOINT,
    "PB_rate": PB_RATE_PARAMETER,
    "PB_midpoint": PB_MIDPOINT,
}

if SIGNATURE_JSON.exists() and CANDIDATE_CSV.exists():
    old_signature = json.loads(SIGNATURE_JSON.read_text(encoding="utf-8"))
    if old_signature != current_signature:
        raise RuntimeError(
            "The existing candidate CSV was produced with a different split/prior/configuration. "
            "Rename or delete the output folder before continuing."
        )
else:
    SIGNATURE_JSON.write_text(json.dumps(current_signature, indent=2), encoding="utf-8")

if RESUME_GENERATION and CANDIDATE_CSV.exists():
    existing_candidates = pd.read_csv(CANDIDATE_CSV)
else:
    existing_candidates = pd.DataFrame()

existing_keys = set()
if len(existing_candidates):
    existing_keys = set(zip(
        existing_candidates.fruit_id.astype(str),
        existing_candidates.sequence_index.astype(int),
        existing_candidates.target_day.astype(int),
    ))

candidate_rows = existing_candidates.to_dict("records") if len(existing_candidates) else []
error_rows = []
start_time = time.time()
total_expected = len(complete_ids) * SEQUENCES_PER_FRUIT * N_DAYS


def save_candidate_table():
    pd.DataFrame(candidate_rows).to_csv(CANDIDATE_CSV, index=False)
    if error_rows:
        pd.DataFrame(error_rows).to_csv(ERROR_CSV, index=False)


print(f"Planned images: {total_expected}; already complete: {len(existing_keys)}")

for fruit_index, fruit_id in enumerate(complete_ids):
    fruit_rows = complete_sources[complete_sources.fruit_id == fruit_id].sort_values("day")

    for sequence_index in range(SEQUENCES_PER_FRUIT):
        sequence_seed = (
            RANDOM_SEED * 1_000_000
            + fruit_index * 10_000
            + sequence_index * 100
        )

        for _, source_row in fruit_rows.iterrows():
            target_day = int(source_row.day)
            key = (str(fruit_id), int(sequence_index), target_day)
            if key in existing_keys:
                continue

            source_path = Path(source_row.image_path)
            source_image = load_and_square_image(source_path, RESOLUTION)
            prompt = POSITIVE_TEMPLATE.format(stage_phrase=STAGE_PHRASES[target_day])
            initial_strength = float(
                np.clip(STRENGTH_BY_DAY[target_day], MIN_STRENGTH, MAX_STRENGTH)
            )

            final_image = None
            final_metrics = None
            used_seed = None
            used_strength = None
            successful_attempt = None

            for attempt in range(MAX_RETRIES_PER_IMAGE + 1):
                used_seed = int(sequence_seed + target_day + attempt * 10_000_000)
                used_strength = float(
                    np.clip(initial_strength - 0.015 * attempt, MIN_STRENGTH, MAX_STRENGTH)
                )
                generator_device = DEVICE.type if DEVICE.type == "cuda" else "cpu"
                generator = torch.Generator(device=generator_device).manual_seed(used_seed)

                try:
                    with torch.inference_mode():
                        result = pipe(
                            prompt=prompt,
                            negative_prompt=NEGATIVE_PROMPT,
                            image=source_image,
                            strength=used_strength,
                            guidance_scale=GUIDANCE_SCALE,
                            num_inference_steps=NUM_INFERENCE_STEPS + 2 * attempt,
                            generator=generator,
                        )

                    candidate_image = result.images[0].convert("RGB")
                    metrics = score_generated_image(candidate_image, source_image, target_day)
                    final_image = candidate_image
                    final_metrics = metrics
                    successful_attempt = attempt

                    if not bool(metrics["hard_reject"]):
                        break

                except Exception as exc:
                    error_rows.append({
                        "fruit_id": str(fruit_id),
                        "sequence_index": sequence_index,
                        "target_day": target_day,
                        "attempt": attempt,
                        "seed": used_seed,
                        "error": repr(exc),
                    })
                    final_image = None
                    final_metrics = None

            if final_image is None or final_metrics is None:
                final_image = Image.new("RGB", (RESOLUTION, RESOLUTION), color=(0, 0, 0))
                final_metrics = score_generated_image(final_image, source_image, target_day)
                final_metrics["hard_reject"] = 1
                successful_attempt = -1

            out_dir = RAW_DIR / f"fruit_{fruit_id}" / f"sequence_{sequence_index:02d}"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"day{target_day}_seed{used_seed}.jpg"
            final_image.save(out_path, quality=95)

            record = {
                "cultivar": CULTIVAR,
                "fruit_id": str(fruit_id),
                "fruit_index": fruit_index,
                "sequence_index": sequence_index,
                "sequence_seed": int(sequence_seed),
                "target_day": target_day,
                "source_day": target_day,
                "source_path": str(source_path),
                "generated_path": str(out_path),
                "initial_strength": initial_strength,
                "effective_strength": used_strength,
                "seed": int(used_seed),
                "retry_attempt": int(successful_attempt),
                **final_metrics,
            }
            candidate_rows.append(record)
            existing_keys.add(key)
            save_candidate_table()

            elapsed = (time.time() - start_time) / 60.0
            print(
                f"[{len(existing_keys)}/{total_expected}] fruit={fruit_id} seq={sequence_index} "
                f"day={target_day} range={record['range_state_error']:.3f} "
                f"sharp={record['sharpness']:.1f} reject={record['hard_reject']} "
                f"elapsed={elapsed:.1f} min"
            )

            del source_image, final_image
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

save_candidate_table()
print("Candidate generation complete:", len(pd.read_csv(CANDIDATE_CSV)))

print("ALL DONE. Reports folder:", REPORT_DIR)
