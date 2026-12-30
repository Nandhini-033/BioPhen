# Analysis scripts (CPU only)

Set the folders first (Windows: `set NAME=value`; Linux/macOS: `export NAME=value`):

    BIOPHEN_OUTPUTS=<PROJECT>/outputs
    BIOPHEN_RESULTS=<PROJECT>/results

`bash run_all.sh` runs A1, A2, A3, A5 and A7 (and A4/A6 when their inputs exist). Scripts with inputs:

| Script | Paper | Command |
|---|---|---|
| A1 `a1_selection_analyses.py` | Tables 3, 5, 6, 7; Figs. 5, 6 | `python a1_selection_analyses.py` |
| A2 `a2_prior_sensitivity.py` | Table 7 (prior rows) | `python a2_prior_sensitivity.py` |
| A3 `a3_real_and_estimator.py` | Table 8, Fig. 7 | `python a3_real_and_estimator.py` |
| A4 `a4_independent_evaluation.py` | Sec. 4.1 (in-sample runs) | needs `<RESULTS>/L1_inputs/<cultivar>_independent.csv` |
| A5 `a5_downstream.py` | Table 9, Supplementary S2 | `python a5_downstream.py` (`--dedup` for distinct photographs) |
| A6 `a6_expert_ratings.py` | blinded rating, Supplementary S3 | needs the rating sheets in `<RESULTS>/expert/<cultivar>/` |
| A7 `a7_weight_validation.py` | Sec. 4.6 weight validation | see below |
| A8 `a8_classical_selection.py` | colour-pipeline scorer (in-sample runs) | needs L1 outputs in `<RESULTS>/L1_inputs/` |
| A9 `a9_clean_heldout.py` | held-out selections and hue endpoints | `python a9_clean_heldout.py <N1 run folder> <independent csv> <cultivar>` |
| A10 `a10_hue_stage_weight.py` | hue stage error; hue vs weight (Limitations) | `python a10_hue_stage_weight.py "" <independent csv> <candidate csv> <independent csv> [cultivar]` |
| A11 `a11_final_heldout_tables.py` | Table 4 | `python a11_final_heldout_tables.py <nattu run> <nattu independent csv> <poovan run> <poovan independent csv>` |
| A12 `a12_rating_hue_link.py` | rating vs hue change | `python a12_rating_hue_link.py <rating dir> <independent csv> <selection dir>` |
| A13 `a13_paper_figures.py` | Supplementary Fig. S4 | `python a13_paper_figures.py <RESULTS>/A1_selection <nattu held-out predictions csv> <out dir>` |
| A14 `a14_fruit_level_checks.py` | fruit-level checks of the downstream test (Sec. 4.7, Supplementary Table S7) | `python a14_fruit_level_checks.py <classification_to_daywise_matches.csv>` |
| A15 `a15_daywise_downstream.py` | day-labelled downstream test (Table 10, Supplementary Table S8) | `python a15_daywise_downstream.py <PROJECT>/outputs/daywise_features <RESULTS>/A9_clean_heldout` |

## Weight validation (A7)
A7 and A10 read `../data/banana_daily_weight_firmness.csv` by default (data available on request; not included) (override with BIOPHEN_MEASUREMENTS).
For the 157-fruit held-out Nattu values, point A7 to the N1 phenotype file:

    BIOPHEN_NATTU_PHENOTYPES=<PROJECT>/outputs/obj1_biophen_run12_nattu_clean_heldout/cache/nattu_classical_phenotypes.csv
    python a7_weight_validation.py

Expected: Poovan rho 0.92/0.84 overall and 0.26/0.19 within day (n = 484 fruit-days);
Nattu 0.85/0.82 overall and 0.28/0.30 within day (n = 628).
