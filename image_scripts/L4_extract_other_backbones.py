"""
L4 — Features from other ImageNet backbones for the downstream experiment (R2-8).

Re-uses the exact image lists stored in the existing EfficientNet-B0 cache files
(real_train / real_val / real_test / all_topk_candidates .npz), so every backbone sees identical images.
Writes cache_<backbone>/<same names>.npz; then run on CPU:
    python a5_downstream.py --cache cache_resnet50 --backbone-only

Usage:
  python L4_extract_other_backbones.py --down-dir <outputs/obj1_biophen_run10b_topk_final_paper> \
         --backbones resnet50 convnext_tiny vit_b_16
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps, ImageFile
from torch.utils.data import DataLoader, Dataset
from torchvision import models

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass
ImageFile.LOAD_TRUNCATED_IMAGES = True
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BACKBONES = {
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2, "fc"),
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1, "classifier.2"),
    "vit_b_16": (models.vit_b_16, models.ViT_B_16_Weights.IMAGENET1K_V1, "heads"),
}


class DS(Dataset):
    def __init__(self, paths, tf):
        self.p, self.tf = paths, tf

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        with Image.open(self.p[i]) as im:
            return self.tf(ImageOps.exif_transpose(im).convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--down-dir", required=True)
    ap.add_argument("--backbones", nargs="+", default=list(BACKBONES))
    a = ap.parse_args()
    src = Path(a.down_dir) / "cache"
    for name in a.backbones:
        ctor, w, head = BACKBONES[name]
        net = ctor(weights=w)
        parent = net
        parts = head.split(".")
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], nn.Identity())
        net = net.to(DEV).eval()
        tf = w.transforms()
        dst = Path(a.down_dir) / f"cache_{name}"
        dst.mkdir(exist_ok=True)
        for f in ["real_train", "real_val", "real_test", "all_topk_candidates"]:
            z = np.load(src / f"{f}.npz", allow_pickle=True)
            feats = []
            with torch.no_grad():
                for x in DataLoader(DS(list(z["paths"]), tf), batch_size=64, num_workers=2):
                    feats.append(net(x.to(DEV)).flatten(1).cpu().numpy())
            np.savez_compressed(dst / f"{f}.npz", X=np.concatenate(feats).astype(np.float32), y=z["y"],
                                paths=z["paths"])
            print(name, f, "done")


if __name__ == "__main__":
    main()
