"""
L1 — INDEPENDENT re-measurement of every candidate image and its real source image.
     (R1-4, R3-1, R3-11; also supports R1-7)

Run on the machine that holds the images (GPU recommended for Mask R-CNN; CPU works, ~1-2 s/image).

Two measurements that were NEVER used for candidate ranking:
  A. The classical colour pipeline (Mask R-CNN banana mask + HSV/Lab peel rules), copied verbatim
     from 03_Poovan_Cross_Cultivar_Validation.ipynb, cell 3. It is the reference that the
     EfficientNet-B0 estimator was trained to imitate, applied directly to the pixels.
  B. CIELab colorimetry inside the same banana mask: mean L*, a*, b*, chroma C*ab and hue angle h_ab,
     plus the dark-area fraction (L* < 50). Peel hue angle is the standard instrumental index of
     banana ripening (green ~ 115-120 deg -> yellow ~ 85-95 deg -> brown < 70 deg).

Usage:
  python L1_independent_colour_rescoring.py --candidates <run10a_all_sequence_candidate_images.csv> --out nattu_independent.csv
  python L1_independent_colour_rescoring.py --candidates <poovan_all_sequence_candidate_images.csv> --out poovan_independent.csv
Then copy the two CSVs to <RESULTS>/L1_inputs/; the CPU analysis (a4_independent_evaluation.py) does the rest.
The script resumes if interrupted.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps, ImageFile
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass
ImageFile.LOAD_TRUNCATED_IMAGES = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MASK_SCORE_THRESHOLD = 0.45
MASK_MAX_DIM = 512

weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
BANANA = weights.meta["categories"].index("banana")
mask_model = maskrcnn_resnet50_fpn_v2(weights=weights).to(DEVICE).eval().requires_grad_(False)


def load_rgb(path, max_dim=None, square=False):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if square:  # same centre crop as the generation pipeline, so source and candidate are comparable
            w, h = im.size
            s = min(w, h)
            im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((512, 512), Image.Resampling.LANCZOS)
        if max_dim and max(im.size) > max_dim:
            sc = max_dim / max(im.size)
            im = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.Resampling.LANCZOS)
        return np.asarray(im)


# ----------------------------- verbatim from notebook 03, cell 3 -----------------------------
def largest_reasonable_components(mask):
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    height, width = mask.shape
    output = np.zeros_like(mask, dtype=np.uint8)
    minimum_area = max(150, int(0.002 * height * width))
    maximum_area = int(0.92 * height * width)
    for index in range(1, count):
        area = stats[index, cv2.CC_STAT_AREA]
        cx, cy = centroids[index]
        central = 0.02 * width <= cx <= 0.98 * width and 0.02 * height <= cy <= 0.98 * height
        if minimum_area <= area <= maximum_area and central:
            output[labels == index] = 1
    return output.astype(bool)


def fallback_colour_mask(rgb):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    hue, sat, val = hsv[..., 0].astype(np.float32), hsv[..., 1].astype(np.float32), hsv[..., 2].astype(np.float32)
    lab_b = lab[..., 2].astype(np.float32)
    cand = ((hue >= 2) & (hue <= 105) & ((sat >= 18) | (lab_b >= 130)) & (val >= 18)).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    return largest_reasonable_components(cand)


def banana_mask(rgb):
    H, W = rgb.shape[:2]
    resized, scale = rgb, 1.0
    if max(H, W) > MASK_MAX_DIM:
        scale = MASK_MAX_DIM / max(H, W)
        resized = cv2.resize(rgb, (max(1, int(W * scale)), max(1, int(H * scale))), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(resized.copy()).permute(2, 0, 1).float() / 255.0
    with torch.no_grad():
        pr = mask_model([t.to(DEVICE)])[0]
    labels, scores = pr["labels"].cpu().numpy(), pr["scores"].cpu().numpy()
    masks = pr["masks"].cpu().numpy()[:, 0]
    sel = (labels == BANANA) & (scores >= MASK_SCORE_THRESHOLD)
    if sel.any():
        comb, src, best = np.max(masks[sel], axis=0) >= 0.5, "maskrcnn", float(scores[sel].max())
    else:
        comb, src = fallback_colour_mask(resized), "fallback_colour"
        bs = scores[labels == BANANA]
        best = float(bs.max()) if len(bs) else 0.0
    comb = largest_reasonable_components(comb)
    if scale != 1.0:
        comb = cv2.resize(comb.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    if comb.sum() < 150:
        comb, src = fallback_colour_mask(rgb), "fallback_colour"
    return comb.astype(bool), src, best


def sig(v):
    return 1.0 / (1.0 + np.exp(-np.clip(v, -30, 30)))


def classical_and_lab(rgb):
    mask, src, score = banana_mask(rgb)
    if mask.sum() < 150:
        raise ValueError("Banana ROI too small")
    k = max(3, int(round(min(mask.shape) * 0.012)))
    k += (k % 2 == 0)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((k, k), np.uint8), 1).astype(bool)
    if inner.sum() < 100:
        inner = mask.copy()
    f = rgb.astype(np.float32) / 255.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    lab8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hue, sat, val, light = hsv[..., 0], hsv[..., 1] / 255.0, hsv[..., 2] / 255.0, lab8[..., 0] / 255.0
    exg = sig(((2 * g - r - b) - 0.02) / 0.10)
    ghue = np.exp(-0.5 * ((hue - 58.0) / 18.0) ** 2)
    chroma_support = sig((sat - 0.14) / 0.06)
    vis_green = 0.60 * exg + 0.40 * ghue * chroma_support
    pgl = float(np.clip(1.0 - np.mean(vis_green[inner]), 0, 1))
    warm = np.exp(-0.5 * ((hue - 13.0) / 10.0) ** 2) * sig((sat - 0.20) / 0.07) * sig((0.86 - val) / 0.08)
    local_dark = sig(((cv2.GaussianBlur(light, (0, 0), sigmaX=7, sigmaY=7) - light) - 0.025) / 0.020)
    dark_over = sig((0.52 - val) / 0.075) * (0.40 + 0.60 * np.clip(1.0 - vis_green, 0, 1))
    brown_p = np.maximum(warm * np.maximum(0.45, local_dark), dark_over)
    pb = float(np.clip(0.55 * np.mean((brown_p[inner] >= 0.35).astype(np.float32)) + 0.45 * np.mean(brown_p[inner]), 0, 1))
    # ---- CIELab colorimetry (float conversion gives true L* 0-100, a*, b*) ----
    labf = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    L, A, B = labf[..., 0][inner], labf[..., 1][inner], labf[..., 2][inner]
    a_m, b_m = float(np.mean(A)), float(np.mean(B))
    return dict(indep_PGL=pgl, indep_PB=pb, L_star=float(np.mean(L)), a_star=a_m, b_star=b_m,
                chroma=float(np.hypot(a_m, b_m)), hue_angle=float(np.degrees(np.arctan2(b_m, a_m)) % 360),
                dark_fraction=float(np.mean(L < 50)), roi_fraction=float(mask.mean()), mask_source=src,
                mask_score=score)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--path-remap", nargs=2, metavar=("OLD_PREFIX", "NEW_PREFIX"),
                    help="if image paths in the CSV point to an old location")
    a = ap.parse_args()
    cand = pd.read_csv(a.candidates)
    jobs = []
    for _, r in cand.iterrows():
        jobs.append(("generated", str(r.generated_path), r.fruit_id, int(r.sequence_index), int(r.target_day)))
    for (f, d), src in cand.groupby(["fruit_id", "target_day"]).source_path.first().items():
        jobs.append(("source", str(src), f, -1, int(d)))
    out = Path(a.out)
    done = set(pd.read_csv(out).image_path) if out.exists() else set()
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    todo = [j for j in jobs if j[1] not in done]
    print(f"{len(jobs)} images, {len(todo)} to process on {DEVICE}")
    for i, (kind, p, f, m, d) in enumerate(todo, 1):
        pp = p.replace(a.path_remap[0], a.path_remap[1]) if a.path_remap else p
        try:
            # sources get the same 512x512 centre crop that was fed to the generator
            res = classical_and_lab(load_rgb(pp, max_dim=640, square=(kind == "source")))
            res["error"] = ""
        except Exception as exc:
            res = dict(error=repr(exc))
        rows.append(dict(kind=kind, image_path=p, fruit_id=f, sequence_index=m, target_day=d, **res))
        if i % 25 == 0 or i == len(todo):
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"[{i}/{len(todo)}]")
    print("saved", out)


if __name__ == "__main__":
    main()
