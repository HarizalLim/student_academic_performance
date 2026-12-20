
from pathlib import Path
import joblib
import sklearn

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "model_outputs"

MODEL_FILES = {
    "Scenario A - With G1 and G2":
        MODEL_DIR / "With_G1_G2_decision_tree.pkl",

    "Scenario B - Without G1 and G2":
        MODEL_DIR / "Without_G1_G2_decision_tree.pkl",
}

print("=" * 65)
print("STUDENT ACADEMIC PERFORMANCE - MODEL AUDIT")
print("=" * 65)

print(f"\nScikit-learn version: {sklearn.__version__}")

for scenario, model_path in MODEL_FILES.items():

    print("\n" + "=" * 65)
    print(scenario)
    print("=" * 65)

    if not model_path.exists():
        print(f"ERROR: Model not found: {model_path}")
        continue

    try:
        pipeline = joblib.load(model_path)

        print("\n[1] Pipeline type:")
        print(type(pipeline))

        print("\n[2] Pipeline steps:")
        for name, step in pipeline.steps:
            print(f"- {name}: {type(step).__name__}")

        print("\n[3] Expected input columns:")

        if hasattr(pipeline, "feature_names_in_"):
            for column in pipeline.feature_names_in_:
                print(f"- {column}")
        else:
            print("feature_names_in_ not available")

        print("\n[4] Expected number of features:")
        print(getattr(pipeline, "n_features_in_", "Unavailable"))

        print("\n[5] Model classes:")
        print(pipeline.classes_)

        print("\n[6] Decision Tree information:")

        classifier = pipeline.steps[-1][1]

        if hasattr(classifier, "get_depth"):
            print(f"Tree depth: {classifier.get_depth()}")
            print(f"Number of leaves: {classifier.get_n_leaves()}")
        else:
            print("Tree depth unavailable")

        print("\n[7] Model loading: SUCCESS")

    except Exception as error:
        print("\nMODEL LOADING FAILED")
        print(f"Error: {type(error).__name__}: {error}")

print("\n" + "=" * 65)
print("AUDIT COMPLETED")
print("=" * 65)
