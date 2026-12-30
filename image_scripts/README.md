# Scripts that read images (GPU recommended)

Install: `pip install -r requirements_image_scripts.txt`

| Script | Purpose (paper) | Command |
|---|---|---|
| `L0_fix_paths.py` | rewrite the image paths stored in the candidate CSVs to your folders; writes `*_local.csv` and checks every file exists | `python L0_fix_paths.py --dataset-daywise <DATA> --biophen-root <PROJECT>` |
| `L1_independent_colour_rescoring.py` | classical colour pipeline and CIELab hue of generated and source images (Table 4, Sec. 4.1) | `python L1_independent_colour_rescoring.py --candidates <candidates_local.csv> --out <cultivar>_independent.csv` |
| `L2_image_quality_metrics.py` | KID, FID, precision/recall (Sec. 4.1) | `python L2_image_quality_metrics.py --cultivar <c> --candidates <csv> --selected-dir <RESULTS>/A1_selection --out <c>_image_quality.csv` |
| `L3_build_expert_rating_kit.py` | builds the blinded rating sheets (Supplementary S3) | `python L3_build_expert_rating_kit.py --cultivar poovan --candidates <csv> --selected-dir <RESULTS>/A1_selection --out rating_kit` |
| `L4_extract_other_backbones.py` | ResNet-50, ConvNeXt-Tiny, ViT-B/16 features (Supplementary Table S4) | `python L4_extract_other_backbones.py --down-dir <PROJECT>/outputs/obj1_biophen_run10b_topk_final_paper` |
| `L5_extract_downstream_features.py` | features for the downstream experiment (Table 9) | `python L5_extract_downstream_features.py --class-root <CLASSIFICATION_DATA> --topk-csv <run10b_topk_selected_candidates_local.csv> --out <PROJECT>/outputs/obj1_biophen_run10b_topk_final_paper/cache` |
| `L6_extract_daywise_features.py` | features of the ambient daily photographs and the held-out candidates for the day-labelled test (Table 10) | `python L6_extract_daywise_features.py --daywise-root <DATA>\ambient --candidate-csv <nattu_all_sequence_candidate_images.csv> --candidate-csv <poovan_all_sequence_candidate_images.csv> --out <PROJECT>/outputs/daywise_features` |
| `match_classification_to_daywise.py` | links each classification photograph to its fruit by perceptual hashing (input of A14) | `python match_classification_to_daywise.py --class-root <CLASSIFICATION_DATA> --daywise-root <DATA>\ambient --out classification_to_daywise_matches.csv` |

`<DATA>` = unzipped Zenodo image folder; `<PROJECT>` = folder that holds `outputs/`;
`<CLASSIFICATION_DATA>` = classification set with `train/`, `validate/`, `test/`.
