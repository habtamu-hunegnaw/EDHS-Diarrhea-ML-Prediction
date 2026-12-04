# EDHS-Diarrhea-ML-Prediction
Machine learning prediction of medical treatment-seeking behavior for childhood diarrhea using EDHS data.
# Predicting Healthcare-Seeking Behavior for Childhood Diarrhea in Ethiopia Using Explainable Machine Learning

A pooled analysis of the 2005, 2011, 2016, and 2024–2025 Ethiopia Demographic and Health Surveys (EDHS).

## Study overview

This project develops and evaluates machine-learning models to predict whether caregivers sought medical treatment or advice for children younger than five years who experienced diarrhea during the two weeks preceding the survey.

- **Analytical sample:** 5,764 children
- **Outcome:** `Medical_Treatment_Sought` (1 = medical treatment/advice sought; 0 = not sought)
- **Outcome distribution (unweighted):** 2,140 (37.13%) sought care; 3,624 (62.87%) did not
- **Predictors:** 26 harmonized child, maternal, household socioeconomic, and environmental predictors
- **Survey rounds:** 2005, 2011, 2016, and 2024–2025
- **Algorithms evaluated:** 8
- **Pipeline configurations compared:** 37, including class-balancing alternatives
- **Final selected model:** Gradient Boosting without class balancing, selected using nested cross-validation

## Main reported results

| Evaluation | Metric | Result |
|---|---:|---:|
| Nested cross-validation | ROC-AUC | 0.6757 |
| Nested cross-validation | ROC-AUC SD | 0.0108 |
| Nested cross-validation | PR-AUC | 0.5456 |
| Independent test set | ROC-AUC | 0.6940 |
| Independent test set | PR-AUC | 0.5668 |
| Test set, threshold 0.50 | Sensitivity | 0.2780 |
| Test set, threshold 0.50 | Specificity | 0.8855 |
| Test set, threshold 0.3802 | Sensitivity | 0.6355 |
| Test set, threshold 0.3802 | Specificity | 0.6290 |
| Test set, threshold 0.3802 | Accuracy | 0.6314 |
| Test set, threshold 0.3802 | F1-score | 0.5614 |

The threshold of 0.3802 was selected using training-set out-of-fold predictions, not by optimizing on the independent test set. The test-set results show a sensitivity–specificity trade-off.

## SHAP interpretation

The final Gradient Boosting model was interpreted using SHAP. The most influential predictors reported in the manuscript included survey year, region, childhood fever, child age, electricity availability, household wealth, maternal age, maternal education, and maternal literacy.

The leading aggregated mean absolute SHAP contributions reported were:

| Predictor | Mean absolute aggregated SHAP |
|---|---:|
| Survey year | 0.2507 |
| Region | 0.1493 |
| Childhood fever | 0.1134 |

SHAP values describe how the fitted model uses predictors; they do not establish causal effects.

## Repository structure

```text
.
├── README.md
├── LICENSE
├── CITATION.cff
├── .gitignore
├── requirements.txt
├── data/
│   └── README.md
├── notebooks/
│   └── README.md
├── src/
│   └── README.md
├── results/
│   ├── experiment_summary.md
│   ├── reported_metrics.csv
│   └── figures/
│       └── README.md
├── models/
│   └── README.md
└── docs/
    └── reproducibility.md
```

## Data access and responsible sharing

The underlying EDHS microdata are subject to DHS Program access conditions. **Do not upload restricted DHS microdata, direct identifiers, or files that you are not authorized to redistribute.** The `data/` folder contains instructions only. Eligible researchers should request the source datasets through the DHS Program and comply with the applicable terms of use.

Only add derived datasets or extracts if their publication is explicitly permitted. Do not publish individual-level records merely because identifiers have been removed.

## Reproducibility

1. Obtain the EDHS source files through the authorized DHS Program process.
2. Place permitted local input files in the appropriate local data directory; do not commit restricted files.
3. Review the data harmonization and preprocessing documentation.
4. Install dependencies using `pip install -r requirements.txt`.
5. Run the notebooks or scripts in the documented order.
6. Compare regenerated outputs with the reported results in `results/`.

**Important:** This repository package is a publication-ready organizational scaffold and study summary. It does not contain the original analysis notebooks, raw EDHS data, fitted model binaries, the 38 experiment files, or the original run logs. Add those actual artifacts from the experiment workspace before claiming that the full computational experiment is reproducible from this repository.

## Limitations to retain when reporting results

- Performance estimates are unweighted and should not be described as survey-weighted nationally representative model-performance estimates.
- A random train/test split does not demonstrate generalization to a future EDHS round; temporal validation is still needed.
- The selected model has moderate discrimination.
- The model is for research evaluation, not a validated individual clinical decision-support tool.
- Further calibration, uncertainty estimation, survey-design-aware assessment, and temporal validation are needed.

## Suggested citation

See `CITATION.cff`. Update author names, publication details, and the repository DOI after publication.
