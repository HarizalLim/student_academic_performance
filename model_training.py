
# ============================================================
# STUDENT ACADEMIC PERFORMANCE
# MACHINE LEARNING MODEL TRAINING
# ============================================================

import os
import json
import joblib
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    make_scorer
)

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

DATA_PATH = "Dataset/Student-mat.csv"
OUTPUT_DIR = "model_outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42

# ------------------------------------------------------------
# 2. LOAD DATASET
# ------------------------------------------------------------

print("=" * 60)
print("STUDENT ACADEMIC PERFORMANCE - MODEL TRAINING")
print("=" * 60)

df = pd.read_csv(DATA_PATH, sep=";")

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)

# ------------------------------------------------------------
# 3. CREATE TARGET VARIABLE
# ------------------------------------------------------------

# G3 >= 10 = Pass
# G3 < 10 = Fail

df["Result"] = (df["G3"] >= 10).astype(int)

print("\nTarget distribution:")
print(df["Result"].value_counts())
print("\n0 = Fail | 1 = Pass")

# ------------------------------------------------------------
# 4. DEFINE TWO SCENARIOS
# ------------------------------------------------------------


# ------------------------------------------------------------
# 4. DEFINE SELECTED FEATURES FOR TWO SCENARIOS
# ------------------------------------------------------------

# Scenario A: With Previous Grades
# Uses academic grades and selected supporting factors.
features_with_grades = [
    "G1",
    "G2",
    "age",
    "Fjob",
    "traveltime"
]

# Scenario B: Without Previous Grades
# Focuses on behavioral and academic risk factors.
features_without_grades = [
    "failures",
    "absences",
    "schoolsup",
    "traveltime"
]

scenarios = {
    "With_G1_G2": features_with_grades,
    "Without_G1_G2": features_without_grades
}

# Verify selected features
for scenario_name, features in scenarios.items():
    missing_features = [
        feature for feature in features
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features in {scenario_name}: "
            f"{missing_features}"
        )

    print(f"\n{scenario_name} selected features:")
    print(features)

all_results = []

# ------------------------------------------------------------
# 5. TRAINING FUNCTION
# ------------------------------------------------------------

fail_f1_scorer = make_scorer(
    f1_score,
    pos_label=0
)

def train_scenario(scenario_name, features):

    print("\n" + "=" * 60)
    print("SCENARIO:", scenario_name)
    print("=" * 60)

    X = df[features]
    y = df["Result"]

    # Identify categorical and numerical features
    categorical_features = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    numerical_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    # One-hot encoding
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            ),
            (
                "numerical",
                "passthrough",
                numerical_features
            )
        ]
    )

    # Stratified 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # --------------------------------------------------------
    # MODEL 1: MAJORITY CLASSIFIER
    # --------------------------------------------------------

    majority_model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DummyClassifier(strategy="most_frequent"))
    ])

    majority_model.fit(X_train, y_train)

    # --------------------------------------------------------
    # MODEL 2: DEFAULT DECISION TREE
    # --------------------------------------------------------

    baseline_tree = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ))
    ])

    baseline_tree.fit(X_train, y_train)

    # --------------------------------------------------------
    # MODEL 3: TUNED DECISION TREE
    # --------------------------------------------------------

    tuned_tree = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ))
    ])

    parameter_grid = {
        "classifier__max_depth": [3, 4, 5, 6, 8, None],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf": [1, 2, 4],
        "classifier__criterion": ["gini", "entropy"],
        "classifier__class_weight": [None, "balanced"]
    }

    cv = StratifiedKFold(
        n_splits=10,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    grid_search = GridSearchCV(
    tuned_tree,
    parameter_grid,
    cv=cv,
    scoring=fail_f1_scorer,
    n_jobs=1,
    verbose=1
)

    print("\nTuning Decision Tree with GridSearchCV...")
    grid_search.fit(X_train, y_train)

    best_tree = grid_search.best_estimator_

    print("Best parameters:", grid_search.best_params_)
    print("Best CV F1-score:", round(grid_search.best_score_, 4))

    
    # --------------------------------------------------------
    # MODEL 4: TUNED RANDOM FOREST
    # --------------------------------------------------------

    random_forest = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            random_state=RANDOM_STATE
        ))
    ])

    rf_parameter_grid = {
        "classifier__n_estimators": [200, 300],
        "classifier__max_depth": [None, 5, 10],
        "classifier__min_samples_leaf": [1, 2, 4],
        "classifier__class_weight": [
            "balanced",
            "balanced_subsample"
        ]
    }

    rf_grid_search = GridSearchCV(
        random_forest,
        rf_parameter_grid,
        cv=cv,
        scoring=fail_f1_scorer,
        n_jobs=1,
        verbose=1
    )

    print("\nTuning Random Forest for FAIL detection...")

    rf_grid_search.fit(X_train, y_train)

    best_random_forest = rf_grid_search.best_estimator_

    print(
        "Best Random Forest parameters:",
        rf_grid_search.best_params_
    )

    print(
        "Best Random Forest CV FAIL F1:",
        round(rf_grid_search.best_score_, 4)
    )

    # --------------------------------------------------------
    # 6. MODEL EVALUATION
    # --------------------------------------------------------

    models = {
        "Majority Classifier": majority_model,
        "Default Decision Tree": baseline_tree,
        "Tuned Decision Tree": best_tree,
        "Random Forest": best_random_forest
    }

    for model_name, model in models.items():

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test, predictions, zero_division=0
        )

        recall = recall_score(
            y_test, predictions, zero_division=0
        )

        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        auc = roc_auc_score(y_test, probabilities)

        print("\nMODEL:", model_name)
        print("-" * 40)

        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-score:  {f1:.4f}")
        print(f"ROC-AUC:   {auc:.4f}")

        print("\nClassification Report:")
        print(classification_report(
            y_test,
            predictions,
            target_names=["Fail", "Pass"],
            zero_division=0
        ))

        cm = confusion_matrix(y_test, predictions)

        all_results.append({
            "Scenario": scenario_name,
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
            "ROC-AUC": auc
        })

        # Save confusion matrix
        cm_df = pd.DataFrame(
            cm,
            index=["Actual Fail", "Actual Pass"],
            columns=["Predicted Fail", "Predicted Pass"]
        )

        cm_df.to_csv(
            f"{OUTPUT_DIR}/{scenario_name}_{model_name.replace(' ', '_')}_confusion.csv"
        )

    # --------------------------------------------------------
    # 7. SAVE BEST DECISION TREE
    # --------------------------------------------------------

    joblib.dump(
        best_tree,
        f"{OUTPUT_DIR}/{scenario_name}_decision_tree.pkl"
    )

    # --------------------------------------------------------
    # 8. VISUALIZE DECISION TREE
    # --------------------------------------------------------

    fitted_preprocessor = best_tree.named_steps["preprocessor"]
    fitted_classifier = best_tree.named_steps["classifier"]

    feature_names = fitted_preprocessor.get_feature_names_out()

    plt.figure(figsize=(24, 12))

    plot_tree(
        fitted_classifier,
        feature_names=feature_names,
        class_names=["Fail", "Pass"],
        filled=True,
        rounded=True,
        max_depth=4,
        fontsize=7
    )

    plt.title(f"Decision Tree - {scenario_name}")

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/{scenario_name}_decision_tree.png",
        dpi=200
    )

    plt.close()

    # --------------------------------------------------------
    # 9. FEATURE IMPORTANCE
    # --------------------------------------------------------

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": fitted_classifier.feature_importances_
    }).sort_values(
        by="Importance",
        ascending=False
    )

    importance_df.to_csv(
        f"{OUTPUT_DIR}/{scenario_name}_feature_importance.csv",
        index=False
    )

    print("\nTop 10 Important Features:")
    print(importance_df.head(10).to_string(index=False))


# ------------------------------------------------------------
# 10. RUN BOTH SCENARIOS
# ------------------------------------------------------------

for scenario_name, features in scenarios.items():
    train_scenario(scenario_name, features)

# ------------------------------------------------------------
# 11. SAVE FINAL COMPARISON
# ------------------------------------------------------------

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    f"{OUTPUT_DIR}/model_comparison.csv",
    index=False
)

with open(
    f"{OUTPUT_DIR}/model_comparison.json",
    "w"
) as file:
    json.dump(
        all_results,
        file,
        indent=4
    )

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))

print("\n" + "=" * 60)
print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
print("All results saved in:", OUTPUT_DIR)
print("=" * 60)
