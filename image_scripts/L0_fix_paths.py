"""
L0 — Point the CSV files at your copy of the data (run this first on a new computer).

The CSVs store the original locations, e.g.  E:\\dataset_daywise\\...  and  E:\\banana_biophen_fm\\...
This script writes a copy of each CSV (name ends in _local.csv) with those beginnings replaced by your
new folders, converts the slashes for your system, and checks that every image file exists.

Usage (give the folder where each old folder now is):
  python L0_fix_paths.py \
     --dataset-daywise  /path/to/dataset_daywise \
     --biophen-root     /path/to/banana_biophen_fm

It fixes these CSVs (found automatically under --biophen-root/outputs):
  run10a_all_sequence_candidate_images.csv, poovan_all_sequence_candidate_images.csv,
  poovan_complete_fruit_index_with_roles.csv, run10b_topk_selected_candidates.csv
Then use the *_local.csv files in the L1-L5 commands.
"""
import argparse
import os
from pathlib import Path

import pandas as pd

TARGETS = ["run10a_all_sequence_candidate_images.csv", "poovan_all_sequence_candidate_images.csv",
           "poovan_complete_fruit_index_with_roles.csv", "run10b_topk_selected_candidates.csv"]


def remap(value, mapping):
    v = str(value)
    for old, new in mapping:
        if v.lower().startswith(old.lower()):
            rest = v[len(old):].replace("\\", "/").lstrip("/")
            return str(Path(new) / Path(rest))
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-daywise", required=True, help="your copy of E:\\dataset_daywise")
    ap.add_argument("--biophen-root", required=True, help="your copy of E:\\banana_biophen_fm")
    a = ap.parse_args()
    mapping = [(r"E:\dataset_daywise", a.dataset_daywise), (r"E:\banana_biophen_fm", a.biophen_root),
               ("E:/dataset_daywise", a.dataset_daywise), ("E:/banana_biophen_fm", a.biophen_root)]
    outputs = Path(a.biophen_root) / "outputs"
    found = {t: sorted(outputs.rglob(t)) for t in TARGETS}
    for name, hits in found.items():
        if not hits:
            print(f"[not found] {name}")
            continue
        for f in hits:
            df = pd.read_csv(f)
            cols = [c for c in df.columns if "path" in c.lower()]
            missing = 0
            for c in cols:
                df[c] = df[c].map(lambda v: remap(v, mapping))
                missing += int((~df[c].map(lambda p: os.path.exists(p))).sum())
            out = f.with_name(f.stem + "_local.csv")
            df.to_csv(out, index=False)
            status = "OK, all files found" if missing == 0 else f"WARNING: {missing} files not found"
            print(f"{out}  ({len(df)} rows, columns {cols})  -> {status}")
            if missing:
                c0 = cols[0]
                bad = df.loc[~df[c0].map(os.path.exists), c0].head(3).tolist()
                print("   examples:", *bad, sep="\n   ")


if __name__ == "__main__":
    main()
