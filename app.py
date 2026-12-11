
import streamlit as st

st.set_page_config(
    page_title="Home Loan Credit Risk Prediction",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Home Loan Credit Risk Prediction")

st.markdown(
    "Machine Learning Based Credit Risk Assessment"
)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Customer Risk Prediction",
        "Batch Prediction",
        "Model Performance",
        "About Project"
    ]
)

if page == "Dashboard":

    st.header("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Customer Records", "307,511")
    col2.metric("Best Model", "LightGBM")
    col3.metric("Test ROC-AUC", "0.7790")
    col4.metric("Test Accuracy", "85.46%")

    st.subheader("Project Highlights")

    st.markdown("""
    - End-to-end machine learning workflow
    - Five classification models evaluated
    - Probability calibration
    - Customer risk segmentation
    - Model fairness analysis
    """)

    st.success("Dashboard loaded successfully!")

elif page == "Customer Risk Prediction":

    import pandas as pd
    from predict import predict_risk

    st.header("Individual Customer Risk Prediction")

    st.write(
        "Select an individual customer from a prepared "
        "CSV containing all required model features."
    )

    st.warning(
        "Educational demonstration only. "
        "Do not upload confidential customer data."
    )

    customer_file = st.file_uploader(
        "Upload Customer Data",
        type=["csv"],
        key="individual_customer"
    )

    if customer_file is not None:

        try:
            customer_data = pd.read_csv(customer_file)

            if customer_data.empty:
                st.warning("The uploaded CSV is empty.")

            else:
                selected_customer = st.selectbox(
                    "Select Customer Record",
                    options=range(len(customer_data)),
                    format_func=lambda x: f"Customer {x + 1}"
                )

                selected_data = customer_data.iloc[
                    [selected_customer]
                ].copy()

                with st.expander("View Customer Features"):
                    st.dataframe(selected_data.T.astype(str))

                if st.button("Predict Customer Risk"):

                    result = predict_risk(selected_data)

                    probability = float(
                        result["Default_Probability"].iloc[0]
                    )

                    risk = result["Risk_Category"].iloc[0]

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Default Probability",
                        f"{probability:.2%}"
                    )

                    col2.metric(
                        "Risk Category",
                        risk
                    )

                    st.progress(probability)

                    if risk == "High Risk":
                        st.error("Model classification: High Risk")
                    else:
                        st.success("Model classification: Lower Risk")

                    st.caption(
                        "Risk classification threshold: 16.44%. "
                        "Lower risk does not mean zero risk."
                    )

                    st.subheader("Detailed Prediction")
                    st.dataframe(result)

        except Exception as e:
            st.error(f"Prediction error: {e}")

elif page == "Batch Prediction":

    import pandas as pd
    from predict import predict_risk

    st.header("Batch Credit Risk Prediction")

    st.write(
        "Upload a prepared CSV containing the "
        "171 required model input features."
    )

    st.warning(
        "Educational demonstration only. "
        "Do not upload confidential customer data."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            input_data = pd.read_csv(uploaded_file)

            st.subheader("Input Data Preview")
            st.dataframe(input_data.head())

            st.write("Records:", len(input_data))

            if st.button("Generate Predictions"):

                results = predict_risk(input_data)

                st.subheader("Prediction Results")
                st.dataframe(results)

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Records",
                    len(results)
                )

                col2.metric(
                    "High Risk",
                    int((results["Predicted_Class"] == 1).sum())
                )

                col3.metric(
                    "Lower Risk",
                    int((results["Predicted_Class"] == 0).sum())
                )

                st.download_button(
                    "Download Prediction Results",
                    data=results.to_csv(index=False),
                    file_name="risk_predictions.csv",
                    mime="text/csv"
                )

                st.success("Predictions completed successfully!")

        except Exception as e:
            st.error(f"Prediction error: {e}")

elif page == "Model Performance":

    import pandas as pd
    from pathlib import Path

    BASE_DIR = Path(__file__).resolve().parent
    REPORT_DIR = BASE_DIR / "reports"
    IMAGE_DIR = BASE_DIR / "images"

    st.header("Model Performance Analysis")

    st.write(
        "Evaluation of machine learning models "
        "for credit risk prediction."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Best Model", "LightGBM")
    col2.metric("Test ROC-AUC", "0.7790")
    col3.metric("Test Accuracy", "85.46%")
    col4.metric("Test PR-AUC", "0.2643")

    tabs = st.tabs([
        "Model Comparison",
        "Test Evaluation",
        "Calibration",
        "Feature Importance",
        "Fairness Analysis"
    ])

    def show_image(filename):
        image_path = IMAGE_DIR / filename

        if image_path.exists():
            st.image(
                str(image_path),
                use_container_width=True
            )
        else:
            st.warning(f"Image unavailable: {filename}")

    def show_report(filename):
        report_path = REPORT_DIR / filename

        if report_path.exists():
            st.dataframe(
                pd.read_csv(report_path),
                use_container_width=True
            )
        else:
            st.warning(f"Report unavailable: {filename}")

    with tabs[0]:

        st.subheader("Machine Learning Model Comparison")

        show_report("model_comparison.csv")

        show_image("model_performance_comparison.png")

        show_image("ROC_PR_Model_Comparison.png")

    with tabs[1]:

        st.subheader("Final Test Performance")

        show_report("final_test_performance.csv")

        show_image("final_test_evaluation.png")

        show_image("optimized_confusion_matrix.png")

        st.subheader("Threshold Optimization")

        show_image("threshold_optimization.png")

    with tabs[2]:

        st.subheader("Probability Calibration")

        col1, col2, col3 = st.columns(3)

        col1.metric("Calibration", "Platt Scaling")
        col2.metric("Brier Score", "0.06665")
        col3.metric("Brier Improvement", "62.52%")

        show_image("calibration_comparison.png")

        show_image("model_calibration_curve.png")

        show_report("calibration_comparison.csv")

    with tabs[3]:

        st.subheader("Top 20 Important Features")

        show_image("feature_importance_top20.png")

        show_report("feature_importance.csv")

    with tabs[4]:

        st.subheader("Model Fairness Assessment")

        st.warning(
            "Demographic fairness disparities were identified. "
            "Further validation is required before real-world use."
        )

        show_image("model_fairness_analysis.png")

        st.subheader("Gender Fairness")

        show_report("gender_fairness_report.csv")

        st.subheader("Age Fairness")

        show_report("age_fairness_report.csv")

    st.info(
        "LightGBM was selected as the best evaluated model. "
        "The model remains an educational prototype "
        "and is not approved for production lending decisions."
    )

elif page == "About Project":

    st.header("About Project")

    st.subheader("Home Loan Credit Risk Prediction")

    st.write(
        "An end-to-end machine learning project designed "
        "to estimate loan default probability and analyze "
        "customer credit risk."
    )

    st.subheader("Business Objectives")

    st.markdown("""
- Identify customers with higher default risk.
- Explore machine learning for credit risk assessment.
- Compare multiple classification algorithms.
- Improve probability estimates through calibration.
- Evaluate model reliability and fairness.
    """)

    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Customer Records", "307,511")
    col2.metric("Source Datasets", "7")
    col3.metric("Input Features", "171")

    st.subheader("Project Methodology")

    st.markdown("""
1. Data collection and integration
2. Exploratory data analysis
3. Data cleaning and preprocessing
4. Feature engineering
5. Train-validation-test splitting
6. Machine learning model comparison
7. Threshold optimization
8. Probability calibration
9. Model evaluation and fairness analysis
10. Customer risk segmentation
11. Model serialization and verification
12. Streamlit application development
    """)

    st.subheader("Machine Learning Models Evaluated")

    st.markdown("""
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- LightGBM
    """)

    st.subheader("Key Project Achievements")

    col1, col2 = st.columns(2)

    col1.metric("Best Model", "LightGBM")
    col2.metric("Test ROC-AUC", "0.7790")

    col3, col4 = st.columns(2)

    col3.metric("Test Accuracy", "85.46%")
    col4.metric("Brier Score Improvement", "62.52%")

    st.subheader("Technical Skills and Technologies")

    st.markdown("""
- Python
- Pandas and NumPy
- Scikit-learn
- LightGBM and XGBoost
- Matplotlib and Seaborn
- Feature Engineering
- Imbalanced Classification
- Probability Calibration
- Model Evaluation
- Model Fairness Analysis
- Joblib
- Streamlit
- Git and GitHub
    """)

    st.subheader("Project Limitations")

    st.markdown("""
- Demographic fairness disparities require investigation.
- External validation is required.
- Historical feature timing requires verification.
- Predictions depend on the quality of input data.
- Accuracy alone is insufficient for imbalanced datasets.
- The model is not approved for production lending decisions.
    """)

    st.warning(
        "This application is developed for educational "
        "and portfolio demonstration purposes only."
    )

    st.subheader("Future Enhancements")

    st.markdown("""
- External model validation
- Improved fairness assessment
- SHAP-based model explainability
- Automated feature engineering pipeline
- Model monitoring and drift detection
- API-based model integration
    """)

    st.subheader("Developer")

    st.markdown("""
**Vijayaraja S**

Data Science Portfolio

Machine Learning | Data Analytics | Predictive Modeling
    """)

    st.markdown(
        "[View GitHub Repository]"
        "(https://github.com/Vijayaraja17/"
        "home-loan-credit-risk-prediction)"
    )

else:
    st.header(page)
    st.info("Page unavailable.")

st.divider()
st.caption("Developed by Vijayaraja S | Data Science Portfolio")
st.caption("Educational demonstration only. Not for lending decisions.")
