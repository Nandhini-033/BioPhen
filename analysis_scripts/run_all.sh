#!/usr/bin/env bash
# Run every CPU analysis on the real BioPhen outputs.
#   BIOPHEN_OUTPUTS=/path/to/outputs bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
: "${BIOPHEN_OUTPUTS:?set BIOPHEN_OUTPUTS to the 'outputs' folder}"
export BIOPHEN_RESULTS="${BIOPHEN_RESULTS:-$(pwd)/../results}"
python3 -W ignore a1_selection_analyses.py
python3 -W ignore a2_prior_sensitivity.py
python3 -W ignore a3_real_and_estimator.py
python3 -W ignore a5_downstream.py
python3 -W ignore a7_weight_validation.py
[ -f "${BIOPHEN_MATCHES:-}" ] && python3 -W ignore a14_fruit_level_checks.py "$BIOPHEN_MATCHES" || echo "A14 needs BIOPHEN_MATCHES=<classification_to_daywise_matches.csv>"
[ -d "${BIOPHEN_DAYWISE:-}" ] && python3 -W ignore a15_daywise_downstream.py "$BIOPHEN_DAYWISE" "$BIOPHEN_RESULTS/A9_clean_heldout" || echo "A15 needs BIOPHEN_DAYWISE=<daywise_features folder from L6>"
[ -d "$BIOPHEN_RESULTS/L1_inputs" ] && python3 -W ignore a4_independent_evaluation.py || echo "A4 waits for L1 outputs"
[ -d "$BIOPHEN_RESULTS/expert" ] && python3 -W ignore a6_expert_ratings.py || echo "A6 waits for expert ratings"
