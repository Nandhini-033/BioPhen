"""
L5 — Recreate the four downstream feature files (identical to notebook 02, CELL 1 + CELL 3)
     and record the software versions / GPU used.  Takes about 10-15 minutes on a GPU.

It does NOT run the long classifier experiment.

Usage (Windows example):
  python L5_extract_downstream_features.py ^
     --class-root "<CLASSIFICATION_DATA>" ^
     --topk-csv  "<PROJECT>\\outputs\\obj1_biophen_run10b_topk_final_paper\\reports\\run10b_topk_selected_candidates.csv" ^
     --out       "<PROJECT>\\outputs\\obj1_biophen_run10b_topk_final_paper\\cache"

Writes into --out:
  real_train.npz  real_val.npz  real_test.npz  all_topk_candidates.npz  versions.txt
These five files are read by a5_downstream.py.
"""
import argparse
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageFile, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    print("WARNING: pillow_heif not installed - .heic images cannot be read (pip install pillow-heif)")
ImageFile.LOAD_TRUNCATED_IMAGES = True

CLASSES = ["green", "ripening", "overripe"]
C2I = {c: i for i, c in enumerate(CLASSES)}
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".heic", ".heif"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize([.485, .456, .406], [.229, .224, .225])])


class DS(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        with Image.open(r.path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB").copy()
        return tf(im), int(r.label), str(r.path)


def write_versions(out):
    lines = [f"python {sys.version.split()[0]}", f"platform {platform.platform()}", f"torch {torch.__version__}"]
    for mod in ["torchvision", "diffusers", "transformers", "accelerate", "peft", "sklearn", "numpy", "PIL"]:
        try:
            m = __import__(mod)
            lines.append(f"{mod} {getattr(m, '__version__', '?')}")
        except ImportError:
            lines.append(f"{mod} not installed")
    lines.append(f"cuda {torch.version.cuda}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        lines.append(f"gpu {torch.cuda.get_device_name(0)} ({p.total_memory / 1024 ** 3:.1f} GB)")
    else:
        lines.append("gpu none (CPU)")
    (out / "versions.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


@torch.no_grad()
def extract(net, df, name, out):
    loader = DataLoader(DS(df), batch_size=96, shuffle=False, num_workers=0, pin_memory=True)
    X, y, paths = [], [], []
    for i, (im, lab, pa) in enumerate(loader):
        X.append(net(im.to(DEVICE)).cpu().numpy())
        y.extend(lab.numpy())
        paths.extend(pa)
        print(f"  {name}: {min((i + 1) * 96, len(df))}/{len(df)}", end="\r")
    np.savez_compressed(out / f"{name}.npz", X=np.concatenate(X), y=np.asarray(y),
                        paths=np.asarray(paths, dtype=object))
    print(f"\n  saved {name}.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--class-root", required=True, help="folder with train/validate/test sub-folders")
    ap.add_argument("--topk-csv", required=True, help="run10b_topk_selected_candidates.csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_versions(out)

    rows = []
    for split in ["train", "validate", "test"]:
        for cls in CLASSES:
            folder = Path(a.class_root) / split / cls
            if not folder.exists():
                sys.exit(f"Folder not found: {folder}")
            for p in sorted(folder.rglob("*")):
                if p.is_file() and p.suffix.lower() in VALID_EXTS:
                    rows.append({"path": str(p), "split": split, "label": C2I[cls]})
    real = pd.DataFrame(rows)
    print(real.groupby("split").size().to_string())

    topk = pd.read_csv(a.topk_csv)
    if "label" not in topk:
        topk["label"] = topk["class_name"].map(C2I)
    topk = topk[["path", "label"]].drop_duplicates("path")
    missing = [p for p in topk.path if not Path(p).exists()]
    if missing:
        sys.exit(f"{len(missing)} synthetic images not found, e.g. {missing[0]}  -> check the drive letter/folder")

    net = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT).to(DEVICE)
    net.classifier = nn.Identity()
    net.eval().requires_grad_(False)
    for split, name in [("train", "real_train"), ("validate", "real_val"), ("test", "real_test")]:
        extract(net, real[real.split == split], name, out)
    extract(net, topk, "all_topk_candidates", out)
    print("Done. Features written to:", out)


if __name__ == "__main__":
    main()
