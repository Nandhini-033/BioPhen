"""Find which photographs of the classification dataset show fruits of the daily (longitudinal) dataset.

For every image in the classification set (train/validate/test) the script finds the most similar
photograph in the daily dataset (perceptual hash of the image content, robust to resizing and
re-saving) and records its cultivar, fruit ID, day and view. Images with no close match are
labelled "unmatched" (for example, photographs from the earlier collection).

Run (Anaconda Prompt, in the biophen_rev environment):
    pip install imagehash
    python match_classification_to_daywise.py ^
        --class-root   "<CLASSIFICATION_DATA>" ^
        --daywise-root "<DATA>\\ambient" ^
        --out          classification_to_daywise_matches.csv

--daywise-root is the folder that contains day1 ... day6 (unzipped). Only JPEG/PNG files are hashed
(each HEIC photo also exists as JPEG). Takes about 30-60 minutes; progress is printed.
Send back: classification_to_daywise_matches.csv and classification_match_summary.txt
"""
import argparse
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

try:
    import imagehash
except ImportError:
    sys.exit("Please run:  pip install imagehash")

EXTS = {".jpg", ".jpeg", ".png"}
DAY_FRUIT = re.compile(r"(?i)day\s*[_\-]?\s*(\d)\D{0,3}?([npr])\s*[_\-]?\s*(\d{1,3})")
VIEW = re.compile(r"\((\d+)\)")


def hash_one(path):
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((512, 512))
            return str(path), int(str(imagehash.phash(im, hash_size=8)), 16), int(str(imagehash.dhash(im, hash_size=8)), 16)
    except Exception:
        return str(path), None, None


def hash_all(paths, label, workers):
    out, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(hash_one, paths, chunksize=32), 1):
            out.append(r)
            if i % 500 == 0 or i == len(paths):
                print(f"  {label}: {i}/{len(paths)} hashed ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return out


def popcount64(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--class-root", required=True)
    ap.add_argument("--daywise-root", required=True)
    ap.add_argument("--out", default="classification_to_daywise_matches.csv")
    ap.add_argument("--max-distance", type=int, default=8, help="max combined Hamming distance (pHash+dHash) for a match")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    croot, droot = Path(a.class_root), Path(a.daywise_root)
    cls = [p for p in croot.rglob("*") if p.is_file() and p.suffix.lower() in EXTS]
    day = [p for p in droot.rglob("*") if p.is_file() and p.suffix.lower() in EXTS]
    print(f"classification images: {len(cls)}   daily images: {len(day)}")
    if not cls or not day:
        sys.exit("No images found - check the two folders.")

    # daily photographs: cultivar from folder, day/fruit/view from file name
    drows = []
    for p in day:
        parts = [x.lower() for x in p.parts]
        cultivar = next((x for x in parts if x in {"nattu", "poovan", "rasthali"}), "")
        m = DAY_FRUIT.search(p.stem)
        v = VIEW.search(p.stem)
        dday = next((int(x[3:]) for x in parts if re.fullmatch(r"day\d", x)), None)
        drows.append(dict(day_path=str(p), cultivar=cultivar,
                          day=int(m.group(1)) if m else dday,
                          fruit_id=f"{m.group(2).lower()}{int(m.group(3)):03d}" if m else "",
                          view=int(v.group(1)) if v else 1))
    D = pd.DataFrame(drows)

    print("Hashing daily photographs ...")
    dh = pd.DataFrame(hash_all(day, "daily", a.workers), columns=["day_path", "ph", "dh"]).dropna()
    D = D.merge(dh, on="day_path")
    print("Hashing classification images ...")
    ch = pd.DataFrame(hash_all(cls, "classification", a.workers), columns=["class_path", "ph", "dh"]).dropna()

    dph = D.ph.astype("uint64").to_numpy()
    ddh = D.dh.astype("uint64").to_numpy()
    rows = []
    for _, r in ch.iterrows():
        dist = popcount64(dph ^ np.uint64(r.ph)) + popcount64(ddh ^ np.uint64(r.dh))
        order = np.argsort(dist)[:2]
        best, second = int(dist[order[0]]), int(dist[order[1]]) if len(order) > 1 else 999
        p = Path(r.class_path)
        rel = p.relative_to(croot).parts
        rec = dict(class_path=str(p), split=rel[0] if len(rel) > 1 else "",
                   class_name=rel[1] if len(rel) > 2 else "", file=p.name,
                   distance=best, second_distance=second)
        if best <= a.max_distance:
            m = D.iloc[order[0]]
            rec.update(matched="yes", cultivar=m["cultivar"], fruit_id=m["fruit_id"], day=m["day"], view=m["view"],
                       day_path=m["day_path"])
        else:
            rec.update(matched="no", cultivar="unmatched", fruit_id="", day="", view="", day_path="")
        rows.append(rec)
    R = pd.DataFrame(rows)
    R.to_csv(a.out, index=False)

    lines = [f"classification images hashed: {len(R)}  (match threshold {a.max_distance})",
             "", "by split and matched cultivar:",
             R.groupby(["split", "cultivar"]).size().unstack(fill_value=0).to_string(),
             "", "by class and matched cultivar:",
             R.groupby(["class_name", "cultivar"]).size().unstack(fill_value=0).to_string(),
             "", "distinct matched fruits per cultivar:",
             R[R.matched == "yes"].groupby("cultivar").fruit_id.nunique().to_string(),
             "", "distance of best match (all images):",
             R.distance.describe().round(1).to_string()]
    txt = "\n".join(lines)
    Path(a.out).with_name("classification_match_summary.txt").write_text(txt)
    print("\n" + txt + f"\n\nSaved {a.out} and classification_match_summary.txt")


if __name__ == "__main__":
    main()
