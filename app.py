
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Student Academic Performance",
    page_icon="🎓",
    layout="wide"
)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "Dataset"
OUTPUT_DIR = BASE_DIR / "model_outputs"


# ============================================================
# 2. DATA AND MODEL LOADING
# ============================================================

@st.cache_data
def load_dataset(filename):
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    return pd.read_csv(path, sep=";")


@st.cache_data
def load_model_results():
    path = OUTPUT_DIR / "model_comparison.csv"

    if not path.exists():
        raise FileNotFoundError("Model comparison file not found.")

    return pd.read_csv(path)


@st.cache_resource
def load_prediction_model(model_filename):
    path = OUTPUT_DIR / model_filename

    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")

    return joblib.load(path)


# ============================================================
# 3. MODEL CONFIGURATION
# ============================================================

MODEL_CONFIG = {
    "Scenario A - With G1 and G2": {
        "file": "With_G1_G2_decision_tree.pkl",
        "description": (
            "Predicts student performance using previous grades "
            "(G1 and G2), age, father's job, and travel time."
        )
    },

    "Scenario B - Without G1 and G2": {
        "file": "Without_G1_G2_decision_tree.pkl",
        "description": (
            "Predicts student performance using failures, "
            "absences, school support, and travel time."
        )
    }
}


# ============================================================
# 4. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🎓 Student Analytics")

st.sidebar.caption(
    "Academic Performance Prediction System"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Data Exploration",
        "Model Performance",
        "Student Prediction",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Data Mining & Machine Learning Project"
)


# ============================================================
# 5. DASHBOARD
# ============================================================

if page == "Dashboard":

    st.title("🎓 Student Academic Performance")

    st.write(
        "An interactive machine learning application "
        "for analyzing and predicting student academic performance."
    )

    st.divider()

    dataset_choice = st.selectbox(
        "Select Dataset",
        [
            "Student Mathematics",
            "Student Portuguese"
        ]
    )

    filename = (
        "Student-mat.csv"
        if dataset_choice == "Student Mathematics"
        else "Student-por.csv"
    )

    try:

        df = load_dataset(filename)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Total Students",
                len(df)
            )

        with col2:
            st.metric(
                "Total Features",
                len(df.columns)
            )

        with col3:
            st.metric(
                "Average Final Grade",
                f"{df['G3'].mean():.2f}/20"
            )

        st.divider()

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        st.subheader("Final Grade Distribution")

        st.bar_chart(
            df["G3"].value_counts().sort_index()
        )

        st.subheader("Academic Result Distribution")

        result_counts = pd.Series({
            "Fail": (df["G3"] < 10).sum(),
            "Pass": (df["G3"] >= 10).sum()
        })

        st.bar_chart(result_counts)

    except Exception as e:

        st.error(f"Could not load dashboard: {e}")


# ============================================================
# 6. DATA EXPLORATION
# ============================================================

elif page == "Data Exploration":

    st.title("📊 Data Exploration")

    st.write(
        "Explore student information and academic patterns."
    )

    dataset_choice = st.selectbox(
        "Choose Dataset",
        [
            "Student Mathematics",
            "Student Portuguese"
        ]
    )

    filename = (
        "Student-mat.csv"
        if dataset_choice == "Student Mathematics"
        else "Student-por.csv"
    )

    try:

        df = load_dataset(filename)

        st.subheader("Dataset Information")

        col1, col2 = st.columns(2)

        col1.metric("Rows", df.shape[0])
        col2.metric("Columns", df.shape[1])

        st.subheader("Statistical Summary")

        st.dataframe(
            df.describe(),
            use_container_width=True
        )

        st.subheader("Feature Selection")

        selected_feature = st.selectbox(
            "Select a numerical feature",
            df.select_dtypes(
                include="number"
            ).columns
        )

        st.bar_chart(
            df[selected_feature].value_counts().sort_index()
        )

        st.subheader("Missing Values")

        missing_data = pd.DataFrame({
            "Feature": df.columns,
            "Missing Values": df.isnull().sum().values
        })

        st.dataframe(
            missing_data,
            use_container_width=True
        )

    except Exception as e:

        st.error(f"Error: {e}")



# ============================================================
# 7. MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.title("🤖 Machine Learning Performance")

    st.write(
        "Evaluate and compare classification models "
        "using multiple performance metrics."
    )

    try:

        results = load_model_results()

        # ----------------------------------------------------
        # 7.1 SCENARIO SELECTION
        # ----------------------------------------------------

        selected_scenario = st.selectbox(
            "Select Model Scenario",
            results["Scenario"].unique()
        )

        filtered_results = results[
            results["Scenario"] == selected_scenario
        ].copy()

        st.divider()

        # ----------------------------------------------------
        # 7.2 MODEL COMPARISON
        # ----------------------------------------------------

        st.subheader("Model Comparison")

        st.caption(
        "Note: Precision, Recall, and F1-score in this table "
        "use PASS (class 1) as the positive class. "
        "See the Class-wise Classification Metrics section "
        "below for separate FAIL and PASS evaluation."
        )

        st.dataframe(
            filtered_results.style.format({
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1-score": "{:.2%}",
                "ROC-AUC": "{:.2%}"
            }),
            use_container_width=True,
            hide_index=True
        )

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Accuracy Comparison")

            st.bar_chart(
                filtered_results.set_index("Model")["Accuracy"]
            )

        with col2:

            st.subheader("F1-score Comparison")

            st.bar_chart(
                filtered_results.set_index("Model")["F1-score"]
            )

        st.divider()

        # ----------------------------------------------------
        # 7.3 CONFUSION MATRIX
        # ----------------------------------------------------

        st.subheader("Confusion Matrix")

        selected_model = st.selectbox(
            "Select Classification Model",
            filtered_results["Model"].tolist()
        )

        confusion_filename = (
            f"{selected_scenario}_"
            f"{selected_model.replace(' ', '_')}_confusion.csv"
        )

        confusion_path = OUTPUT_DIR / confusion_filename

        if confusion_path.exists():

            cm_df = pd.read_csv(
                confusion_path,
                index_col=0
            )

            st.write(
                "The confusion matrix compares actual "
                "student results with model predictions."
            )

            st.dataframe(
                cm_df,
                use_container_width=True
            )

            # Extract confusion matrix values
            fail_correct = int(cm_df.iloc[0, 0])
            fail_missed = int(cm_df.iloc[0, 1])
            pass_misclassified = int(cm_df.iloc[1, 0])
            pass_correct = int(cm_df.iloc[1, 1])

            # FAIL metrics
            fail_precision = (
                fail_correct /
                (fail_correct + pass_misclassified)
                if (fail_correct + pass_misclassified) > 0
                else 0
            )

            fail_recall = (
                fail_correct /
                (fail_correct + fail_missed)
                if (fail_correct + fail_missed) > 0
                else 0
            )

            fail_f1 = (
                2 * fail_precision * fail_recall /
                (fail_precision + fail_recall)
                if (fail_precision + fail_recall) > 0
                else 0
            )

            # PASS metrics
            pass_precision = (
                pass_correct /
                (pass_correct + fail_missed)
                if (pass_correct + fail_missed) > 0
                else 0
            )

            pass_recall = (
                pass_correct /
                (pass_correct + pass_misclassified)
                if (pass_correct + pass_misclassified) > 0
                else 0
            )

            pass_f1 = (
                2 * pass_precision * pass_recall /
                (pass_precision + pass_recall)
                if (pass_precision + pass_recall) > 0
                else 0
            )

            # ------------------------------------------------
            # 7.4 CLASSIFICATION REPORT
            # ------------------------------------------------

            st.subheader("Class-wise Classification Metrics")

            report_df = pd.DataFrame({
                "Class": ["FAIL", "PASS"],
                "Precision": [
                    fail_precision,
                    pass_precision
                ],
                "Recall": [
                    fail_recall,
                    pass_recall
                ],
                "F1-score": [
                    fail_f1,
                    pass_f1
                ]
            })

            st.dataframe(
                report_df.style.format({
                    "Precision": "{:.2%}",
                    "Recall": "{:.2%}",
                    "F1-score": "{:.2%}"
                }),
                use_container_width=True,
                hide_index=True
            )

            # ------------------------------------------------
            # 7.5 FAIL DETECTION ANALYSIS
            # ------------------------------------------------

            st.subheader("Student Failure Detection")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Correctly Detected FAIL",
                    fail_correct
                )

            with col2:
                st.metric(
                    "Missed FAIL Students",
                    fail_missed
                )

            with col3:
                st.metric(
                    "FAIL Recall",
                    f"{fail_recall:.2%}"
                )

            st.info(
                f"The {selected_model} identified "
                f"{fail_correct} out of "
                f"{fail_correct + fail_missed} actual FAIL students."
            )

        else:

            st.warning(
                f"Confusion Matrix file not found: "
                f"{confusion_filename}"
            )

    except Exception as e:

        st.error(
            f"Could not load model performance: {e}"
        )


# ============================================================
# 8. STUDENT PREDICTION
# ============================================================

elif page == "Student Prediction":

    st.title("🎯 Student Academic Performance Prediction")

    st.write(
        "Enter student information to predict the likelihood "
        "of passing or failing the final mathematics examination."
    )

    st.info(
        "This prediction system uses trained Decision Tree "
        "models based on the UCI Student Mathematics dataset."
    )

    st.divider()

    # --------------------------------------------------------
    # 8.1 SELECT MODEL SCENARIO
    # --------------------------------------------------------

    st.subheader("Step 1 - Select Prediction Scenario")

    selected_scenario = st.radio(
        "Choose prediction model:",
        list(MODEL_CONFIG.keys()),
        horizontal=False
    )

    config = MODEL_CONFIG[selected_scenario]

    st.caption(config["description"])

    st.divider()

    # --------------------------------------------------------
    # 8.2 LOAD DATASET AND MODEL
    # --------------------------------------------------------

    try:

        reference_df = load_dataset("Student-mat.csv")

        model = load_prediction_model(config["file"])

        feature_columns = list(
            model.feature_names_in_
        )

        expected_features = {
            "Scenario A - With G1 and G2": [
                "G1", "G2", "age", "Fjob", "traveltime"
            ],
            "Scenario B - Without G1 and G2": [
                "failures", "absences", "schoolsup", "traveltime"
            ]
        }

        if set(feature_columns) != set(expected_features[selected_scenario]):
            st.error("Model features do not match the selected scenario.")
            st.stop()

        # Validate model features against dataset
        missing_columns = [
            col
            for col in feature_columns
            if col not in reference_df.columns
        ]

        if missing_columns:

            st.error(
                f"Dataset is missing required features: "
                f"{missing_columns}"
            )

            st.stop()

        # Validate model scenario
        if (
            selected_scenario.startswith("Scenario A")
            and not {"G1", "G2"}.issubset(feature_columns)
        ):

            st.error(
                "Scenario A model does not contain G1 and G2."
            )

            st.stop()

        if (
            selected_scenario.startswith("Scenario B")
            and (
                "G1" in feature_columns
                or "G2" in feature_columns
            )
        ):

            st.error(
                "Scenario B model unexpectedly contains G1 or G2."
            )

            st.stop()

    except Exception as e:

        st.error(
            f"Could not initialize prediction system: {e}"
        )

        st.stop()

    st.success(
        f"Model loaded successfully. "
        f"{len(feature_columns)} input features detected."
    )

    # --------------------------------------------------------
    # 8.3 DYNAMIC STUDENT INPUT FORM
    # --------------------------------------------------------

    st.subheader("Step 2 - Enter Student Information")

    st.write(
        "Complete the following fields. Available categorical "
        "values and numerical ranges are based on the training dataset."
    )

    input_data = {}

    with st.form("student_prediction_form"):

        input_columns = st.columns(3)

        for index, column in enumerate(feature_columns):

            series = reference_df[column]

            with input_columns[index % 3]:

                if pd.api.types.is_numeric_dtype(series):

                    min_value = int(series.min())
                    max_value = int(series.max())

                    default_value = int(
                        round(series.median())
                    )

                    input_data[column] = st.number_input(
                        label=column,
                        min_value=min_value,
                        max_value=max_value,
                        value=default_value,
                        step=1,
                        key=f"input_{selected_scenario}_{column}"
                    )

                else:

                    options = sorted(
                        series.dropna().astype(str).unique().tolist()
                    )

                    if not options:

                        st.error(
                            f"No available categories for {column}"
                        )

                        st.stop()

                    input_data[column] = st.selectbox(
                        label=column,
                        options=options,
                        key=f"input_{selected_scenario}_{column}"
                    )

        st.divider()

        submitted = st.form_submit_button(
            "🚀 Predict Student Performance",
            use_container_width=True,
            type="primary"
        )

    # --------------------------------------------------------
    # 8.4 RUN PREDICTION
    # --------------------------------------------------------

    if submitted:

        try:

            # Construct DataFrame in exact training column order
            input_df = pd.DataFrame(
                [input_data],
                columns=feature_columns
            )

            # Ensure correct data types
            for column in feature_columns:

                if column in reference_df.select_dtypes(
                    include="number"
                ).columns:

                    input_df[column] = pd.to_numeric(
                        input_df[column]
                    )

                else:

                    input_df[column] = input_df[
                        column
                    ].astype(str)

            # Actual ML inference
            prediction = model.predict(input_df)[0]

            probabilities = model.predict_proba(
                input_df
            )[0]




            # Map probability to class labels
            probability_map = {
                int(class_label): float(probability)
                for class_label, probability in zip(
                    model.classes_,
                    probabilities
                )
            }

            fail_probability = probability_map.get(0, 0.0)
            pass_probability = probability_map.get(1, 0.0)

            predicted_result = (
                "PASS"
                if int(prediction) == 1
                else "FAIL"
            )

            # ------------------------------------------------
            # 8.5 RISK ASSESSMENT
            # ------------------------------------------------

            if fail_probability >= 0.60:

                risk_level = "High Risk"
                risk_color = "error"

            elif fail_probability >= 0.30:

                risk_level = "Moderate Risk"
                risk_color = "warning"

            else:

                risk_level = "Low Risk"
                risk_color = "success"

            st.divider()

            st.header("Step 3 - Prediction Results")

            if predicted_result == "PASS":

                st.success(
                    "Predicted Academic Result: PASS"
                )

            else:

                st.error(
                    "Predicted Academic Result: FAIL"
                )

            # Result metrics
            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Fail Probability",
                    f"{fail_probability * 100:.2f}%"
                )

            with col2:

                st.metric(
                    "Pass Probability",
                    f"{pass_probability * 100:.2f}%"
                )

            with col3:

                st.metric(
                    "Academic Risk",
                    risk_level
                )

            # ------------------------------------------------
            # 8.6 PROBABILITY VISUALIZATION
            # ------------------------------------------------

            st.subheader("Prediction Probability Distribution")

            probability_df = pd.DataFrame({
                "Result": ["Fail", "Pass"],
                "Probability": [
                    fail_probability,
                    pass_probability
                ]
            }).set_index("Result")

            st.bar_chart(
                probability_df,
                y="Probability"
            )

            # ------------------------------------------------
            # 8.7 INTERPRETATION
            # ------------------------------------------------

            st.subheader("Prediction Interpretation")

            if risk_level == "High Risk":

                st.warning(
                    "The model indicates a high risk of academic "
                    "failure. Consider reviewing the student's "
                    "academic situation and providing additional support."
                )

            elif risk_level == "Moderate Risk":

                st.warning(
                    "The model indicates a moderate risk of academic "
                    "failure. Monitoring academic progress may be useful."
                )

            else:

                st.success(
                    "The model indicates a relatively low risk of "
                    "academic failure based on the provided information."
                )

            st.caption(
                "Risk categories are application-defined thresholds "
                "based on predicted Fail probability: below 30% = Low, "
                "30%-59.99% = Moderate, and 60% or above = High."
            )

            st.divider()

            # ------------------------------------------------
            # 8.8 INPUT SUMMARY
            # ------------------------------------------------

            with st.expander("View Submitted Student Information"):

                st.dataframe(
                    input_df.T.rename(
                        columns={0: "Input Value"}
                    ),
                    use_container_width=True
                )

            st.caption(
                "Important: This is a machine learning prediction, "
                "not a guaranteed academic outcome or a final decision. "
                "The displayed probabilities are model estimates and "
                "should not automatically be interpreted as calibrated "
                "real-world probabilities."
            )

        except Exception as e:

            st.error(
                f"Prediction failed: {type(e).__name__}: {e}"
            )


# ============================================================
# 9. ABOUT PROJECT
# ============================================================

elif page == "About Project":

    st.title("About This Project")

    st.markdown("""
    ### Student Academic Performance Prediction

    This project applies Data Mining and Machine Learning
    techniques to analyze student academic performance.

    **Project Objectives:**

    - Explore student academic datasets.
    - Identify important factors affecting performance.
    - Train and compare classification models.
    - Predict student academic outcomes.
    - Identify students who may need additional academic support.

    **Machine Learning Algorithms:**

    - Majority Classifier
    - Decision Tree
    - Tuned Decision Tree
    - Random Forest

    **Prediction Scenarios:**

    - Scenario A: With G1 and G2.
    - Scenario B: Without G1 and G2.

    **Technology Stack:**

    - Python
    - Pandas
    - Scikit-learn
    - Streamlit
    - Joblib

    **Dataset:**

    UCI Student Performance Dataset.
    """)

    st.divider()

    st.caption(
        "Student Academic Performance | Data Mining Project"
    )
