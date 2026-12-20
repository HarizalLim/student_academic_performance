
from pathlib import Path
import pandas as pd
import joblib

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "Dataset"
MODEL_DIR = BASE_DIR / "model_outputs"

# Load Mathematics dataset
df = pd.read_csv(
    DATA_DIR / "Student-mat.csv",
    sep=";"
)

models = {
    "Scenario A - With G1 and G2":
        MODEL_DIR / "With_G1_G2_decision_tree.pkl",

    "Scenario B - Without G1 and G2":
        MODEL_DIR / "Without_G1_G2_decision_tree.pkl"
}

print("=" * 60)
print("TESTING ACTUAL MACHINE LEARNING PREDICTIONS")
print("=" * 60)

# Use an existing dataset record for testing
sample = df.iloc[[0]]

# Actual result is used ONLY for comparison
actual_grade = sample["G3"].iloc[0]
actual_result = "Pass" if actual_grade >= 10 else "Fail"

print(f"\nActual G3: {actual_grade}")
print(f"Actual result: {actual_result}")

for scenario, model_path in models.items():

    print("\n" + "-" * 60)
    print(scenario)
    print("-" * 60)

    pipeline = joblib.load(model_path)

    # Use exactly the columns expected by the model
    expected_columns = list(pipeline.feature_names_in_)

    X_input = sample[expected_columns].copy()

    # Predict
    prediction = pipeline.predict(X_input)[0]
    probabilities = pipeline.predict_proba(X_input)[0]

    predicted_result = (
        "Pass" if prediction == 1 else "Fail"
    )

    print("\nInput validation:")
    print("Expected columns:", len(expected_columns))
    print("Received columns:", X_input.shape[1])
    print("Column match:", 
          list(X_input.columns) == expected_columns)

    print("\nPrediction result:")
    print("Predicted class:", predicted_result)

    print("\nPrediction probabilities:")

    for class_label, probability in zip(
        pipeline.classes_,
        probabilities
    ):
        class_name = (
            "Fail" if class_label == 0 else "Pass"
        )

        print(
            f"{class_name}: {probability * 100:.2f}%"
        )

    print("\nInference: SUCCESS")

print("\n" + "=" * 60)
print("BOTH MODEL PREDICTION TESTS COMPLETED")
print("=" * 60)
