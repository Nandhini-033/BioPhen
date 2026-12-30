# BioPhen: phenotype-guided sequence-level quality control for generative augmentation

Code for the article:

> Nandhini E and Vadivu G. "BioPhen: Phenotype-Guided Sequence-Level Quality Control for Generative
> Augmentation of Longitudinal Banana-Ripening Images". *Cogent Food & Agriculture* (2027).
> DOI: [to be added on publication]

BioPhen generates candidate Day 1–5 image sequences for each banana fruit with a frozen Stable Diffusion
v1.5 image-to-image model and selects the sequence that best agrees with the stage ranges, day-to-day
change and monotonic progression of greenness loss and browning learned from real fruits.
Supplementary Section S1 of the article lists which script produces each table and figure.

## 1. Data
The data are **not included** in this repository. As stated in the article, the data that support the
findings are available on request from the corresponding author, because they form part of ongoing
related research. The code expects the following layout:

- Daily images: `<DATA>/ambient/day1 ... day6/{nattu,poovan,rasthali}/...`
- Daily weight and firmness records: `data/banana_daily_weight_firmness.csv`
  (columns `banana_id, day, weight_g, firmness`; used by A7 and A10)
- Three-class classification images (Table 9, A14):
  `<CLASSIFICATION_DATA>/{train,validate,test}/{green,ripening,overripe}/...`

The individual blinded-rating score sheets are not shared, to protect the anonymity of the raters;
the analysis script (A6) is included and the aggregated ratings are given in Supplementary Table S6.

## 2. Environment
    conda create -n biophen python=3.10 -y
    conda activate biophen
    pip install -r original_experiments/requirements.txt
    pip install -r image_scripts/requirements_image_scripts.txt
Install PyTorch with CUDA for your GPU. Steps marked GPU need a CUDA GPU (6 GB is enough);
the first run downloads Stable Diffusion v1.5 (~4 GB), Mask R-CNN and EfficientNet weights.
Analysis scripts read two environment variables:
    BIOPHEN_OUTPUTS = folder that holds the run folders (default: ./outputs next to this README)
    BIOPHEN_RESULTS = folder for analysis results     (default: ./results next to this README)

## 3. Order of work
| Step | What | Where | GPU |
|---|---|---|---|
| 1 | In-sample Nattu run, downstream run, Poovan run, same-backbone evaluation | `original_experiments/` notebooks 01–04 (set the data paths in the first cell; see CONFIGURATION.md) | yes |
| 2 | Held-out Nattu run (157 fruits: 101 / 25 / 31) | `clean_heldout_run/N1_clean_pipeline.py` | yes |
| 3 | Independent colour measurement and hue (L1), image-quality metrics (L2), extra backbones (L4), downstream features (L5, L6), fruit matching of the classification photographs | `image_scripts/` | yes |
| 4 | Statistics, ablations, sensitivity, downstream, weight validation, held-out tables | `analysis_scripts/` | no |

Generation uses fixed seeds; regenerated images can still differ slightly between GPUs and library
versions, but every comparison selects from one saved candidate pool, so comparisons between selection
strategies are unaffected.

## 4. Folders
- `original_experiments/` notebooks 01–04, `CONFIGURATION.md` (every setting), `requirements.txt`
- `clean_heldout_run/` N1 (held-out Nattu pipeline), N2 (higher-strength test)
- `image_scripts/` L0–L6 and `match_classification_to_daywise.py` (scripts that read images)
- `analysis_scripts/` A1–A15 and `biophen_core.py` (scoring, selection, paired statistics)
- `data/` place the daily weight and firmness file here (not included)
See the README in each folder for commands.

## 5. Citation
If you use this code, please cite the article above (see `CITATION.cff`).

## 6. Licence
Code: MIT licence (see `LICENSE`). The data are not covered by this licence.

## Contact
Nandhini E (corresponding author), Department of Data Science and Business Systems, School of Computing,
SRM Institute of Science and Technology, Kattankulathur, Chennai, India.
