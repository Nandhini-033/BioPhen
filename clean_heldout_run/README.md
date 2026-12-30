# Held-out Nattu experiment (N1) and higher-strength test (N2)

N1 uses the same method as the Poovan experiment (notebook 03) with a fruit-level split:
157 Nattu fruits with photographs on all of Day 1–5 -> 101 prior-training, 25 prior-validation and
31 held-out evaluation fruits (fixed seed). The phenotype estimator is trained only on the
prior-training fruits (early stopping on prior-validation), the prior is fitted only on the 126 prior
fruits, and candidates are generated only for the 31 held-out fruits (8 sets x 5 days = 1,240 images).

Run (re-running the same command resumes after a stop):

    python N1_clean_pipeline.py --cultivar nattu --dataset-root "<DATA>/ambient" --project-root "<PROJECT>" --min-fruit-number 31 --eval-fraction 0.20 --max-eval 32

`<DATA>/ambient` must contain `day1 ... day6/nattu/`. Outputs go to
`<PROJECT>/outputs/obj1_biophen_run12_nattu_clean_heldout/` (`cache/`, `reports/`, generated images).
`--stop-after index|phenotypes|estimator|prior` stops early.

Approximate times on an RTX 3060 Laptop GPU: indexing 15–20 min, colour phenotypes 20–30 min,
estimator training 20–40 min, prior fit 1 min, generation of 1,240 images about 1 hour (about 3 s per image).

Next steps:

    python ../image_scripts/L1_independent_colour_rescoring.py --candidates "<PROJECT>/outputs/obj1_biophen_run12_nattu_clean_heldout/reports/nattu_all_sequence_candidate_images.csv" --out nattu_clean_independent.csv
    python ../analysis_scripts/a9_clean_heldout.py "<PROJECT>/outputs/obj1_biophen_run12_nattu_clean_heldout" nattu_clean_independent.csv nattu

N2 (higher generation strength, 10 fruits; Sec. 4.1 "Generation strength") takes the same arguments
plus `--strength-offset 0.20 --limit-fruits 10 --sequences 16`.
