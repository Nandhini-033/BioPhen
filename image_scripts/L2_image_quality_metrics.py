"""
L2 — Established generative-image metrics (R1-18): KID (primary; unbiased for small n) and FID (reported
     with a caution because n is small), plus Inception-feature precision/recall (k-NN manifold, k=3).

Compares, per cultivar and selection method, the 115/120 selected generated images with the real
same-day SOURCE images of the same fruits, and also reports the whole candidate pool.

Usage:
  pip install torchmetrics[image] torch-fidelity
  python L2_image_quality_metrics.py --candidates <..._all_sequence_candidate_images.csv> \
         --selected-dir <results/A1_selection> --cultivar nattu --out nattu_image_quality.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
METHODS = ["Random-valid", "Visual-only", "State-only", "BioPhen"]


def load(paths, square=False):
    out = []
    for p in paths:
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            if square:
                w, h = im.size
                s = min(w, h)
                im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
            im = im.resize((299, 299), Image.Resampling.BICUBIC)
            out.append(torch.from_numpy(np.asarray(im)).permute(2, 0, 1))
    return torch.stack(out).to(torch.uint8)


def inception_feats(imgs):
    fid = FrechetInceptionDistance(feature=2048).to(DEV)
    feats = []
    for i in range(0, len(imgs), 32):
        feats.append(fid.inception(imgs[i:i + 32].to(DEV)).cpu())
    return torch.cat(feats).double()


def prec_recall(real, fake, k=3):
    def radii(x):
        d = torch.cdist(x, x)
        return d.kthvalue(k + 1, dim=1).values
    rr, rf = radii(real), radii(fake)
    d_fr = torch.cdist(fake, real)
    precision = (d_fr <= rr[None, :]).any(1).float().mean().item()
    recall = (d_fr.T <= rf[None, :]).any(1).float().mean().item()
    return precision, recall


def metrics(real_imgs, fake_imgs, subset):
    fid = FrechetInceptionDistance(feature=2048).to(DEV)
    kid = KernelInceptionDistance(subset_size=min(subset, len(real_imgs), len(fake_imgs))).to(DEV)
    for i in range(0, len(real_imgs), 32):
        fid.update(real_imgs[i:i + 32].to(DEV), real=True)
        kid.update(real_imgs[i:i + 32].to(DEV), real=True)
    for i in range(0, len(fake_imgs), 32):
        fid.update(fake_imgs[i:i + 32].to(DEV), real=False)
        kid.update(fake_imgs[i:i + 32].to(DEV), real=False)
    km, ks = kid.compute()
    p, r = prec_recall(inception_feats(real_imgs), inception_feats(fake_imgs))
    return dict(FID=float(fid.compute()), KID_x1000=1000 * float(km), KID_sd_x1000=1000 * float(ks),
                precision=p, recall=r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--selected-dir", required=True)
    ap.add_argument("--cultivar", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--subset", type=int, default=50)
    a = ap.parse_args()
    torch.manual_seed(0)
    cand = pd.read_csv(a.candidates)
    cand["fruit_id"] = cand.fruit_id.astype(str)
    rows = []
    sel0 = pd.read_csv(Path(a.selected_dir) / f"{a.cultivar}_selected_BioPhen.csv")
    fruits = set(sel0.fruit_id.astype(str))
    src = cand[cand.fruit_id.isin(fruits)].groupby(["fruit_id", "target_day"]).source_path.first()
    real = load(src.tolist(), square=True)
    for m in METHODS + ["Whole candidate pool"]:
        if m == "Whole candidate pool":
            g = cand[cand.fruit_id.isin(fruits) & (cand.hard_reject == 0)]
        else:
            s = pd.read_csv(Path(a.selected_dir) / f"{a.cultivar}_selected_{m}.csv")
            s["fruit_id"] = s.fruit_id.astype(str)
            g = cand.merge(s[["fruit_id", "sequence_index"]], on=["fruit_id", "sequence_index"])
        fake = load(g.generated_path.tolist())
        r = dict(cultivar=a.cultivar, method=m, n_generated=len(fake), n_real=len(real),
                 **metrics(real, fake, a.subset))
        rows.append(r)
        print(r)
    # reference: split the real images in two halves (real-vs-real floor)
    idx = torch.randperm(len(real))
    h = len(real) // 2
    rows.append(dict(cultivar=a.cultivar, method="Real vs real (half split, floor)", n_generated=h, n_real=h,
                     **metrics(real[idx[:h]], real[idx[h:2 * h]], a.subset)))
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("saved", a.out)


if __name__ == "__main__":
    main()
