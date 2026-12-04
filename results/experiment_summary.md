# Experiment summary

## Dataset and target

Pooled EDHS 2005, 2011, 2016, and 2024–2025 data; 5,764 under-five children with recent diarrhea. The binary target was `Medical_Treatment_Sought`.

Unweighted outcome counts:
- Positive (sought medical treatment/advice): 2,140 (37.13%)
- Negative (did not seek medical treatment/advice): 3,624 (62.87%)

Twenty-six predictors were used.

## Model development and selection

The experiment compared eight machine-learning algorithms and 37 pipeline configurations incorporating alternative class-balancing strategies. The documented workflow included repeated stratified cross-validation, randomized hyperparameter tuning, nested cross-validation, and independent test-set evaluation.

Gradient Boosting without class balancing was selected based on nested cross-validation performance:
- ROC-AUC: 0.6757
- ROC-AUC SD: 0.0108
- PR-AUC: 0.5456

## Independent test evaluation

- ROC-AUC: 0.6940
- PR-AUC: 0.5668

At threshold 0.50:
- Sensitivity: 0.2780
- Specificity: 0.8855

At threshold 0.3802, chosen from training-set out-of-fold predictions:
- Sensitivity: 0.6355
- Specificity: 0.6290
- Accuracy: 0.6314
- F1-score: 0.5614

## SHAP

SHAP analysis was reported on a reproducibly selected sample of 300 test observations. Leading aggregated mean absolute SHAP values:
- Survey year: 0.2507
- Region: 0.1493
- Childhood fever: 0.1134

Other influential predictors included child age, electricity availability, household wealth, maternal age, maternal education, and maternal literacy.

## Important interpretation

These are the results recorded in the current project manuscript and experiment discussion. Before publication, reconcile every metric with the original saved run outputs and ensure the manuscript, figures, tables, and repository all report the same values. The model was not survey-weighted, and temporal validation, calibration, bootstrap confidence intervals, and survey-design-aware evaluation were identified as further work.
