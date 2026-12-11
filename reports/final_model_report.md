# Home Loan Credit Risk Prediction

## Final Model Performance Report

### Recommended Model: LightGBM

LightGBM achieved the highest validation ROC-AUC
of 0.7738 and Average Precision of 0.2657.

Final independent test ROC-AUC: 0.7790.

At the optimized raw threshold of 0.6632,
the model achieved:

- Accuracy: 85.46%
- Precision: 26.09%
- Recall: 43.74%
- F1 Score: 0.3269

Probability calibration improved the Brier Score
by 62.52%.

The calibrated classification threshold is 0.1644.

### Business Findings

Observed default rates increased across risk groups:

- Low Risk: 2.15%
- Medium Risk: 8.26%
- High Risk: 26.09%

### Limitations

- Highly imbalanced target distribution.
- Approximately 56.26% of actual defaulters
  were missed at the optimized threshold.
- Classification error rates differ across
  demographic groups.
- External validation is required.
- Business-specific cost analysis is required.

### Final Recommendation

LightGBM is recommended for prototype integration
and further development.

Real-world lending deployment requires additional
validation, fairness mitigation, regulatory review,
monitoring and appropriate human oversight.