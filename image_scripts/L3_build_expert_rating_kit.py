"""
L3 — Blinded expert-rating kit (R1-4, R1-18, R3-1, R3-11). No GPU needed; needs the images.

Builds, for a random subset of evaluation fruits, one Day 1–Day 5 STRIP per condition:
    Real (the actual same-fruit source images), Random-valid, Visual-only, State-only, BioPhen
Strips are shuffled and given anonymous codes. Raters never see the method or the real/synthetic status.

Output folder:
  strips/S001.jpg ...          one 5-panel strip per code (Day labels only)
  rating_sheet.xlsx            one row per strip, drop-down answers, one copy per rater
  KEY_do_not_send.csv          code -> fruit, condition  (keep this yourself)
  INSTRUCTIONS_for_raters.txt

Usage:
  python L3_build_expert_rating_kit.py --cultivar poovan --candidates <poovan_all_sequence_candidate_images.csv> \
      --selected-dir <results/A1_selection> --n-fruits 12 --out expert_kit_poovan
Recommended: 12 fruits x 5 conditions = 60 strips (about 25-35 minutes per rater), 3 raters.
"""
import argparse
import random
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from PIL import Image, ImageDraw, ImageFont, ImageOps

METHODS = {"Random-valid": "Random-valid", "Visual-only": "Visual-only", "State-only": "State-only",
           "BioPhen": "BioPhen"}
TILE = 400


def square(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        s = min(w, h)
        return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((TILE, TILE), Image.Resampling.LANCZOS)


def strip(paths_by_day, out):
    canvas = Image.new("RGB", (TILE * 5 + 40, TILE + 56), "white")
    d = ImageDraw.Draw(canvas)
    font = None
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"):
        try:
            font = ImageFont.truetype(name, 30)
            break
        except OSError:
            pass
    if font is None:
        try:
            font = ImageFont.load_default(size=30)
        except TypeError:
            font = ImageFont.load_default()
    for i, day in enumerate(range(1, 6)):
        x = 8 + i * (TILE + 6)
        canvas.paste(square(paths_by_day[day]), (x, 50))
        d.text((x + TILE // 2, 26), f"Day {day}", fill="black", font=font, anchor="mm")
    canvas.save(out, quality=92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cultivar", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--selected-dir", required=True)
    ap.add_argument("--n-fruits", type=int, default=12)
    ap.add_argument("--raters", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--calib-index", default=None,
                    help="poovan_complete_fruit_index_with_roles.csv: adds 3 REAL calibration series from prior (non-evaluation) fruits")
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    out = Path(a.out)
    (out / "strips").mkdir(parents=True, exist_ok=True)
    cand = pd.read_csv(a.candidates)
    cand["fruit_id"] = cand.fruit_id.astype(str)
    sel = {}
    for m in METHODS:
        f = Path(a.selected_dir) / f"{a.cultivar}_selected_{m}.csv"
        s = pd.read_csv(f)
        s["fruit_id"] = s.fruit_id.astype(str)
        sel[m] = s.set_index("fruit_id").sequence_index
    fruits = sorted(set.intersection(*[set(s.index) for s in sel.values()]))
    fruits = sorted(rnd.sample(fruits, min(a.n_fruits, len(fruits))))
    items = []
    for f in fruits:
        fc = cand[cand.fruit_id == f]
        items.append((f, "Real", fc.groupby("target_day").source_path.first().to_dict()))
        for m in METHODS:
            g = fc[fc.sequence_index == int(sel[m][f])]
            items.append((f, m, g.set_index("target_day").generated_path.to_dict()))
    rnd.shuffle(items)
    key = []
    for i, (f, m, p) in enumerate(items, 1):
        code = f"S{i:03d}"
        strip(p, out / "strips" / f"{code}.jpg")
        key.append(dict(code=code, fruit_id=f, condition=m))
    pd.DataFrame(key).to_csv(out / "KEY_do_not_send.csv", index=False)

    # calibration examples: real series of fruits that are NOT in the rating set
    if a.calib_index:
        idx = pd.read_csv(a.calib_index)
        idx["fruit_id"] = idx.fruit_id.astype(str)
        idx = idx[(idx.role != "evaluation") & ~idx.fruit_id.isin(fruits)]
        if "source_sharpness" in idx:
            idx = idx.sort_values("source_sharpness", ascending=False)
        calib_ids = rnd.sample(sorted(idx.fruit_id.unique()), 3)
        (out / "calibration_examples").mkdir(exist_ok=True)
        for k, f in enumerate(calib_ids, 1):
            g = idx[idx.fruit_id == f].groupby("day").image_path.first().to_dict()
            if set(range(1, 6)) <= set(g):
                strip(g, out / "calibration_examples" / f"REAL_example_{k}.jpg")

    for r in range(1, a.raters + 1):
        wb = Workbook()
        ws = wb.active
        ws.title = "Ratings"
        head = ["Strip code", "Q1 Photographic realism (1-5)", "Q2 Plausibility of the Day 1→5 ripening progression (1-5)",
                "Q3 Number of images that do NOT match their labelled day (0-5)",
                "Q4 Implausible artefacts present? (none/minor/major)", "Q5 Browning pattern natural? (1-5)",
                "Q6 Real photographs or generated? (real/generated/unsure)", "Comments (optional, only if any)"]
        ws.append(["Rater ID:", "", "Experience (years):", "", "Field:", ""])
        ws.append(head)
        for k in key:
            ws.append([k["code"]] + [""] * 7)
        for c in ws[2]:
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = PatternFill("solid", fgColor="1F4E79")
            c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[2].height = 75
        for col, w in zip("ABCDEFGH", [11, 16, 22, 20, 20, 16, 20, 40]):
            ws.column_dimensions[col].width = w
        n = len(key) + 2
        for col, formula in [("B", '"1,2,3,4,5"'), ("C", '"1,2,3,4,5"'), ("D", '"0,1,2,3,4,5"'),
                             ("E", '"none,minor,major"'), ("F", '"1,2,3,4,5"'), ("G", '"real,generated,unsure"')]:
            dv = DataValidation(type="list", formula1=formula, allow_blank=True)
            ws.add_data_validation(dv)
            dv.add(f"{col}3:{col}{n}")
        ws.freeze_panes = "B3"
        wb.save(out / f"rating_sheet_rater{r}.xlsx")

    (out / "INSTRUCTIONS_for_raters.txt").write_text(f"""Banana ripening image assessment ({a.cultivar})

Each file in the 'strips' folder shows five images of ONE banana labelled Day 1 to Day 5 of storage at ambient
temperature. Some strips are real photographs and some contain computer-generated images. Please rate every strip
independently, in any order, without consulting other raters.

Q1 Photographic realism: 1 = clearly artificial ... 5 = indistinguishable from a real photograph.
Q2 Ripening progression: does the change from Day 1 to Day 5 look like what a real fruit of this cultivar would do?
   1 = biologically implausible (e.g. re-greening, browning that appears then disappears) ... 5 = fully plausible.
Q3 How many of the five images do NOT look like their labelled day (too green / too ripe for that day)? 0-5.
Q4 Implausible artefacts (deformed fruit, extra fruit, impossible texture, smeared spots): none / minor / major.
Q5 Is the browning/spotting pattern natural (shape, spread, location of sugar spots and patches)? 1-5.
Q6 Do you think the strip consists of real photographs or generated images?

BEFORE YOU START: open the folder 'calibration_examples'. These are REAL photographs of three bananas
from Day 1 to Day 5, so you can see how this cultivar normally ripens. They are not part of the rating.

Some fruits carry a small paper tag with a handwritten number. Please ignore the tag and judge the banana itself.

Use the drop-down lists in the sheet. The Comments column is optional: leave it empty unless you want to add a note. Expected time: about 30 minutes. Thank you.
""")
    print(f"{len(key)} strips for {len(fruits)} fruits written to {out}")


if __name__ == "__main__":
    main()
