"""L6: EfficientNet-B0 features for the day-labelled downstream test.

Extracts 1280-d ImageNet EfficientNet-B0 features (same preprocessing as L5) for
  (a) every ambient daily photograph   <daywise-root>/day<d>/<cultivar>/day<d>_<fruit> (k).jpg
  (b) every generated candidate listed in the Nattu and Poovan candidate CSVs.

Usage (Windows example):
  python L6_extract_daywise_features.py --daywise-root "<DATA>\\ambient" ^
      --candidate-csv "<PROJECT>\\outputs\\obj1_biophen_run12_nattu_clean_heldout\\reports\\nattu_all_sequence_candidate_images.csv" ^
      --candidate-csv "<PROJECT>\\outputs\\obj1_biophen_run10a_poovan_cross_cultivar\\reports\\poovan_all_sequence_candidate_images.csv" ^
      --out "<PROJECT>\\outputs\\daywise_features"
Outputs: daywise_real.npz, daywise_candidates.npz (keys X, paths) and matching *_meta.csv.
"""
import argparse, re, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
try:
    import pillow_heif; pillow_heif.register_heif_opener()
except Exception:
    pass

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".bmp", ".tif", ".tiff", ".webp"}
TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
FRUIT_RE = re.compile(r"([npr])\s*0*(\d{1,3})", re.I)


def load(p):
    im = Image.open(p); im = ImageOps.exif_transpose(im)
    return TF(im.convert("RGB"))


@torch.no_grad()
def extract(net, paths, name, out, bs=96):
    feats, ok = [], []
    for i in range(0, len(paths), bs):
        batch, keep = [], []
        for p in paths[i:i + bs]:
            try:
                batch.append(load(p)); keep.append(p)
            except Exception as e:
                print("skip", p, e)
        if batch:
            feats.append(net(torch.stack(batch).to(DEVICE)).float().cpu().numpy()); ok += keep
        print(f"{name}: {min(i + bs, len(paths))}/{len(paths)}", end="\r")
    X = np.concatenate(feats).astype(np.float32)
    np.savez_compressed(out / f"{name}.npz", X=X, paths=np.array(ok))
    print(f"\n{name}: {X.shape}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--daywise-root", required=True)
    ap.add_argument("--candidate-csv", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    rows = []
    for dd in sorted(Path(a.daywise_root).glob("day*")):
        m = re.search(r"day\s*(\d+)", dd.name, re.I)
        if not m:
            continue
        day = int(m.group(1))
        for cdir in dd.iterdir():
            if not cdir.is_dir():
                continue
            for p in sorted(cdir.rglob("*")):
                if p.suffix.lower() not in EXTS:
                    continue
                stem = re.sub(r"^day\s*\d+[_\-\s]*", "", p.stem, flags=re.I)
                f = FRUIT_RE.search(stem)
                fid = f"{f.group(1).lower()}{int(f.group(2)):03d}" if f else ""
                rows.append({"path": str(p), "day": day, "cultivar": cdir.name.lower(), "fruit_id": fid})
    real = pd.DataFrame(rows)
    if real.empty:
        sys.exit("No daily photos found - check --daywise-root")
    print(real.groupby(["cultivar", "day"]).size().unstack().to_string())
    print("photos without fruit id:", (real.fruit_id == "").sum())

    cand = pd.concat([pd.read_csv(c) for c in a.candidate_csv], ignore_index=True)
    cand = cand.drop_duplicates("generated_path")
    miss = [p for p in cand.generated_path if not Path(p).exists()]
    if miss:
        sys.exit(f"{len(miss)} candidate images not found, e.g. {miss[0]}")

    net = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT).to(DEVICE)
    net.classifier = nn.Identity(); net.eval()
    ok = extract(net, real.path.tolist(), "daywise_real", out)
    real[real.path.isin(ok)].to_csv(out / "daywise_real_meta.csv", index=False)
    ok = extract(net, cand.generated_path.tolist(), "daywise_candidates", out)
    cand[cand.generated_path.isin(ok)].to_csv(out / "daywise_candidates_meta.csv", index=False)
    print("Done. Send the whole folder:", out)


if __name__ == "__main__":
    main()
