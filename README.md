# Home Loan Credit Risk Prediction

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://home-loan-credit-risk-prediction.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3-blue)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-orange)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-green)

## Project Overview

An end-to-end machine learning project designed to
predict loan default risk, evaluate classification
models, and segment customers based on credit risk.

## Business Objective

- Identify customers with higher default risk.
- Support credit risk assessment.
- Compare multiple machine learning algorithms.
- Improve probability estimates through calibration.
- Analyze model reliability and fairness.

## Dataset Overview

| Parameter | Value |
|---|---:|
| Customer Records | 307,511 |
| Merged Dataset Columns | 177 |
| Model Input Features | 171 |
| Transformed Features | 413 |
| Non-Defaulters | 282,686 |
| Defaulters | 24,825 |
| Default Rate | 8.07% |

## Project Workflow

1. Data collection and integration
2. Data cleaning and preprocessing
3. Exploratory data analysis
4. Feature engineering
5. Model training and evaluation
6. Best model selection
7. Threshold optimization
8. Final test evaluation
9. Feature importance analysis
10. Customer risk segmentation
11. Probability calibration
12. Model fairness analysis
13. Model saving and verification

## Exploratory Data Analysis

![EDA](images/EDA_Analysis.png)

## Machine Learning Models

| Model | Accuracy | Recall | F1 | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|
| LightGBM | 0.7333 | 0.6716 | 0.2891 | 0.7738 | 0.2657 |
| XGBoost | 0.7296 | 0.6692 | 0.2855 | 0.7706 | 0.2624 |
| Logistic Regression | 0.6982 | 0.6850 | 0.2682 | 0.7601 | 0.2462 |
| Random Forest | 0.7743 | 0.5631 | 0.2872 | 0.7528 | 0.2274 |
| Decision Tree | 0.6827 | 0.6515 | 0.2490 | 0.7183 | 0.1947 |

The above results represent validation performance.

![Model Comparison](images/model_performance_comparison.png)

![ROC and PR Curves](images/ROC_PR_Model_Comparison.png)

## Best Model - LightGBM

LightGBM achieved the highest validation ROC-AUC,
average precision and F1 score among the five models.
It also recorded the shortest training time.

## Final Test Performance

| Metric | Result |
|---|---:|
| Test Customers | 46,127 |
| Accuracy | 85.46% |
| Precision | 26.09% |
| Recall | 43.74% |
| F1 Score | 0.3269 |
| ROC-AUC | 0.7790 |
| Average Precision | 0.2643 |
| Optimized Raw Threshold | 0.6632 |
| Calibrated Threshold | 0.1644 |

![Test Evaluation](images/final_test_evaluation.png)

## Threshold Optimization

The classification threshold was optimized to
maximize validation F1 score.

![Threshold Optimization](images/threshold_optimization.png)

## Feature Importance

The most influential features include:

- External credit score mean
- Credit-to-annuity ratio
- External credit scores
- Historical late-payment rate
- Employment duration

![Feature Importance](images/feature_importance_top20.png)

## Customer Risk Segmentation

| Risk Category | Customers | Actual Default Rate |
|---|---:|---:|
| Low Risk | 19,621 | 2.15% |
| Medium Risk | 20,263 | 8.26% |
| High Risk | 6,243 | 26.09% |

![Risk Segmentation](images/customer_risk_segmentation.png)

The observed default rate in the high-risk group
was approximately 12 times that of the low-risk group.

## Probability Calibration

Probability calibration improved the reported
Brier score by 62.52%.

![Calibration](images/calibration_comparison.png)

## Model Reliability and Fairness

- Target and customer ID leakage screening
- Training, validation and test overlap checks
- Probability calibration analysis
- Gender-based fairness analysis
- Age-based fairness analysis
- Saved-model prediction verification

![Fairness Analysis](images/model_fairness_analysis.png)

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- LightGBM
- Matplotlib
- Seaborn
- Joblib
- Jupyter Notebook

## Project Structure

```text
home-loan-credit-risk-prediction/
|-- data/
|-- notebooks/
|   |-- home_loan_credit_risk_prediction.ipynb
|-- models/
|   |-- feature_columns.pkl
|   |-- lightgbm_model.pkl
|   |-- model_metadata.json
|   |-- preprocessor.pkl
|   |-- probability_calibrator.pkl
|-- reports/
|-- images/
|-- requirements.txt
|-- .gitignore
|-- README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Dataset Source

[Home Credit Default Risk - Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data)

Raw datasets are excluded from the GitHub repository.
Obtain the datasets separately under the applicable
dataset terms.

## Project Deliverables

- [Final Notebook](notebooks/home_loan_credit_risk_prediction.ipynb)
- [Model Performance Report](reports/final_model_report.md)
- [Model Comparison](reports/model_comparison.csv)
- [Final Test Results](reports/final_test_performance.csv)
- Trained LightGBM model
- Probability calibrator
- Customer risk segmentation
- Feature importance and fairness reports

## Limitations

The dataset is highly imbalanced, with only 8.07%
of customers belonging to the default class.

Accuracy alone is insufficient because predicting
every customer as a non-defaulter would achieve
approximately 91.93% accuracy.

At the optimized threshold, the model identified
1,629 actual defaulters but missed 2,095.

Fairness analysis identified differences in error
rates across demographic groups that require
further investigation.

A clean notebook rerun from the reorganized
repository has not yet been verified.

This project is intended for educational and
portfolio purposes, not automated lending decisions.

## Future Enhancements

- Streamlit demonstration application
- Independent model validation
- SHAP-based model explainability
- Cost-sensitive threshold optimization
- Model monitoring and drift detection

## Conclusion

LightGBM demonstrated the strongest overall
validation performance among the evaluated models
and achieved a final test ROC-AUC of 0.7790.

The project demonstrates an end-to-end credit risk
modeling workflow, including feature engineering,
model comparison, probability calibration, risk
segmentation and model reliability assessment.

## Author

**Vijayaraja S**

Data Science Portfolio Project

- [LinkedIn](https://www.linkedin.com/in/vijayaraja-s-571221130)
- [GitHub](https://github.com/Vijayaraja17)
