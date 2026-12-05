# Predicting Healthcare-Seeking Behavior for Childhood Diarrhea in Ethiopia Using Explainable Machine Learning

[![Research](https://img.shields.io/badge/Research-EDHS-blue)](https://dhsprogram.com/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-See%20LICENSE-lightgrey)](LICENSE)

A pooled machine-learning analysis of the 2005, 2011, 2016, and 2024–2025 Ethiopia Demographic and Health Surveys (EDHS), developed to predict whether caregivers sought medical treatment or advice for children under five who experienced diarrhea.

**Repository:** https://github.com/habtamu-hunegnaw/EDHS-Diarrhea-ML-Prediction

---

## 1. Project overview

Childhood diarrhea remains an important public-health concern. Timely care-seeking can help prevent complications, yet caregivers do not always seek medical treatment or advice when a child experiences diarrhea. This project applies machine-learning methods to identify patterns associated with healthcare-seeking behavior and evaluate the predictive performance of different models.

The analysis pools eligible observations from four EDHS rounds and uses harmonized child, maternal, household, socioeconomic, and environmental characteristics.

### Study at a glance

| Item | Description |
|---|---|
| Country | Ethiopia |
| Data source | Ethiopia Demographic and Health Survey (EDHS) |
| Survey rounds | 2005, 2011, 2016, and 2024–2025 |
| Study population | Children younger than five who had diarrhea during the two weeks before the survey |
| Analytical sample | 5,764 children |
| Candidate predictors | 26 harmonized variables |
| Outcome | `Medical_Treatment_Sought` |
| Algorithms evaluated | 8 |
| Pipeline configurations compared | 37, including class-balancing alternatives |
| Selected model | Gradient Boosting without class balancing |
| Model interpretation | SHAP |

## 2. Research objective

The primary objective is to develop and evaluate machine-learning models for predicting whether caregivers seek medical treatment or advice for childhood diarrhea in Ethiopia.

Specific objectives are to:

1. Harmonize relevant variables across the selected EDHS survey rounds.
2. Prepare the pooled analytical dataset and define the binary outcome.
3. Compare multiple machine-learning algorithms and pipeline configurations.
4. Evaluate candidate models using cross-validation and an independent test set.
5. select a final model using nested cross-validation.
6. Interpret model predictions using SHAP-based explainability.
7. Report model performance, important predictors, and limitations transparently.

## 3. Dataset and outcome

### 3.1 Data source

The study uses the 2005, 2011, 2016, and 2024–2025 EDHS rounds. The surveys provide information on child health, maternal characteristics, household conditions, and sociodemographic factors.

The analytical population is restricted to children younger than five whose caregivers reported diarrhea during the two weeks preceding the relevant survey.

### 3.2 Outcome variable

The binary dependent variable is:

`Medical_Treatment_Sought`

| Value | Meaning |
|---:|---|
| 1 | Medical treatment or advice was sought |
| 0 | Medical treatment or advice was not sought |

The unweighted outcome distribution in the analytical sample is:

| Outcome | Number | Percentage |
|---|---:|---:|
| Medical treatment/advice sought | 2,140 | 37.13% |
| Medical treatment/advice not sought | 3,624 | 62.87% |
| **Total** | **5,764** | **100.00%** |

### 3.3 Predictors

The analysis uses 26 harmonized predictors covering child characteristics, maternal characteristics, household socioeconomic conditions, and environmental factors. The exact variable definitions and coding should be taken from the analysis notebook and accompanying data documentation.

> **Data access and responsible use:** EDHS microdata are subject to DHS Program access conditions. This repository should not be used to redistribute restricted source data. Researchers must obtain the data through the authorized DHS Program process and comply with its terms of use. Only derived data explicitly permitted for redistribution should be shared.

## 4. Analytical and machine-learning workflow

The project follows a structured workflow:

1. **Data acquisition:** obtain the relevant EDHS datasets through the authorized DHS Program process.
2. **Data preparation:** identify eligible children and extract the variables required for the study.
3. **Harmonization:** align variable definitions and coding across survey rounds.
4. **Outcome construction:** derive `Medical_Treatment_Sought` as a binary target.
5. **Preprocessing:** apply the required missing-data handling, encoding, and feature-processing steps within the modeling workflow to avoid information leakage.
6. **Initial model comparison:** compare candidate algorithms and pipeline configurations using repeated stratified five-fold cross-validation (three repeats; 15 validation folds per configuration).
7. **Model selection and tuning:** use nested cross-validation to assess candidate configurations and select the final model.
8. **Independent evaluation:** evaluate the selected model on the held-out test set.
9. **Threshold assessment:** assess the sensitivity–specificity trade-off using a threshold derived from training-set out-of-fold predictions.
10. **Explainability:** use SHAP to examine global feature importance and the contribution of predictors to model outputs.

The primary model-selection metric is ROC-AUC. Additional measures include PR-AUC, accuracy, precision, recall/sensitivity, F1-score, and specificity.

## 5. Model selection and reported performance

The selected model is **Gradient Boosting without class balancing**, selected through the nested cross-validation process.

### 5.1 Nested cross-validation

| Metric | Result |
|---|---:|
| ROC-AUC | 0.6757 |
| ROC-AUC standard deviation | 0.0108 |
| PR-AUC | 0.5456 |

### 5.2 Independent test-set performance

| Evaluation | Metric | Result |
|---|---|---:|
| Test set | ROC-AUC | 0.6940 |
| Test set | PR-AUC | 0.5668 |
| Threshold = 0.50 | Sensitivity | 0.2780 |
| Threshold = 0.50 | Specificity | 0.8855 |
| Threshold = 0.3802 | Sensitivity | 0.6355 |
| Threshold = 0.3802 | Specificity | 0.6290 |
| Threshold = 0.3802 | Accuracy | 0.6314 |
| Threshold = 0.3802 | F1-score | 0.5614 |

The threshold of **0.3802** was selected using training-set out-of-fold predictions, not by optimizing on the independent test set. The results illustrate the trade-off between sensitivity and specificity when changing the classification threshold. The threshold should therefore be interpreted in relation to the intended research or public-health application.

These are unweighted performance estimates; they should not be described as survey-weighted, nationally representative estimates of predictive performance.

## 6. Model explainability using SHAP

SHAP (SHapley Additive exPlanations) was used to interpret the selected Gradient Boosting model. The analysis examined the contribution of predictors to model predictions and summarized global feature importance.

The leading aggregated predictors reported in the analysis include:

- Survey year
- Region
- Childhood fever
- Child age
- Electricity availability
- Household wealth
- Maternal age
- Maternal education
- Maternal literacy

The leading aggregated mean absolute SHAP contributions reported were:

| Predictor | Mean absolute aggregated SHAP |
|---|---:|
| Survey year | 0.2507 |
| Region | 0.1493 |
| Childhood fever | 0.1134 |

SHAP values describe how the fitted model uses predictors when generating predictions. They do **not** establish causal relationships or show that changing a predictor would cause a change in healthcare-seeking behavior.

## 7. Repository structure

The repository currently organizes the project into the following main folders:

```text
EDHS-Diarrhea-ML-Prediction/
├── README.md
├── checkpoint/     # Experiment checkpoints (where included)
├── data/           # Data documentation and permitted data files
├── figures/        # Generated figures and visualizations
├── models.rar/          # Saved model artifacts (where included)
├── notebooks/      # Analysis and experiment notebooks
└── results/        # Evaluation outputs, tables, and result files
```

The contents of these folders may evolve as the project is updated. Large model binaries and restricted EDHS microdata may be stored outside the Git repository; their absence from the repository does not mean they were not generated during the experiment.

### Important experiment artifacts

The experiment workspace used Google Drive paths including:

```text
/content/drive/MyDrive/Diarrhea/
├── Models/
│   ├── EDHS_Final_Selected_Gradient_Boosting_Model.joblib
│   └── EDHS_Tuned_Candidate_Models.joblib
└── Checkpoints/
    └── EDHS_Complete_Experiment_Checkpoint.joblib
```

These are experiment-workspace paths, not GitHub download links. Add the corresponding artifacts to the repository or provide stable external download links only after confirming that the files are available and may legally be shared.

## 8. Installation and software

Create and activate a Python environment, then install the packages listed in the project's dependency file if one is provided.

```bash
git clone https://github.com/habtamu-hunegnaw/EDHS-Diarrhea-ML-Prediction.git
cd EDHS-Diarrhea-ML-Prediction

python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**Linux/macOS**
```bash
source .venv/bin/activate
```

If `requirements.txt` is present:

```bash
pip install -r requirements.txt
```

The analysis was developed in a Python-based environment. Exact package versions, notebook execution order, and data-preparation instructions should be documented alongside the analysis notebooks to support full computational reproducibility.

## 9. Reproducibility guidance

To reproduce the analysis:

1. Request the required EDHS datasets from the DHS Program and confirm the applicable permissions.
2. Prepare the permitted input files in the locations expected by the notebooks.
3. Review the variable harmonization and outcome-construction steps.
4. Install the project dependencies.
5. Run the notebooks in their documented order.
6. Preserve the specified random seeds and train/test split procedure, where documented.
7. Regenerate model comparisons, nested cross-validation results, test-set metrics, and SHAP outputs.
8. Compare regenerated outputs with the reported results.

For reproducibility, the repository should include the analysis notebooks or scripts, dependency versions, data dictionary, experiment configuration, random seeds, and result tables. Do not claim that the complete experiment can be reproduced from GitHub unless all required code and permitted inputs are actually available.

## 10. Handling large files on GitHub

GitHub's browser upload interface has a file-size limit, so large `.joblib` model and checkpoint files may not upload through the normal **Add file → Upload files** workflow.

For large artifacts:

- Keep restricted EDHS microdata out of the public repository.
- Use **Git Large File Storage (Git LFS)** for large files that are appropriate to version and share.
- Alternatively, store shareable model artifacts in an approved external repository or storage location and provide a stable link and checksum in the documentation.
- Do not commit temporary files, duplicate checkpoints, or sensitive data.

A model file should only be advertised as downloadable after it has actually been uploaded and its access permissions have been checked.

## 11. Limitations and responsible interpretation

- The reported model-performance estimates are unweighted and should not be interpreted as survey-weighted national performance estimates.
- The selected model demonstrates moderate discrimination; performance should not be overstated.
- A random train/test split does not establish generalization to a future EDHS survey round. Temporal validation is needed.
- SHAP feature importance is an interpretation of model behavior, not evidence of causality.
- Further work should consider survey-design-aware evaluation, external or temporal validation, calibration, uncertainty estimation, and assessment across relevant population subgroups.
- The model is intended for research purposes. It is not a clinically validated individual-level decision-support system and should not replace professional healthcare judgment.

## 12. Citation

If you use this repository, please cite the project and the underlying EDHS data sources. Update the repository citation metadata (for example, `CITATION.cff`) with the final author list, publication information, and DOI when these become available.

**Repository:** https://github.com/habtamu-hunegnaw/EDHS-Diarrhea-ML-Prediction

## 13. Acknowledgment

The study uses data from the Ethiopia Demographic and Health Survey program. The authors acknowledge the DHS Program and the institutions responsible for conducting the EDHS surveys. Access to and use of the survey data must follow the DHS Program's authorization and data-use conditions.

---

*This README summarizes the study design and reported experiment results. Keep it synchronized with the actual notebooks, model files, result tables, and figures committed to the repository.*
