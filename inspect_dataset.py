
import pandas as pd
import numpy as np

# ==========================================
# 1. LOAD DATASET
# ==========================================

math_df = pd.read_csv("Dataset/Student-mat.csv", sep=";")
portuguese_df = pd.read_csv("Dataset/Student-por.csv", sep=";")

print("=" * 60)
print("STUDENT ACADEMIC PERFORMANCE DATASET")
print("=" * 60)

# ==========================================
# 2. DATASET DIMENSIONS
# ==========================================

print("\n1. DATASET DIMENSIONS")

print("Mathematics:", math_df.shape)
print("Portuguese:", portuguese_df.shape)

# ==========================================
# 3. COLUMN INFORMATION
# ==========================================

print("\n2. COLUMN NAMES")

print(math_df.columns.tolist())

# ==========================================
# 4. FIRST FIVE RECORDS
# ==========================================

print("\n3. FIRST FIVE STUDENTS")

print(math_df.head())

# ==========================================
# 5. MISSING VALUES
# ==========================================

print("\n4. MISSING VALUES")

print("Mathematics:")
print(math_df.isnull().sum().sum())

print("Portuguese:")
print(portuguese_df.isnull().sum().sum())

# ==========================================
# 6. DUPLICATE RECORDS
# ==========================================

print("\n5. DUPLICATE RECORDS")

print("Mathematics:", math_df.duplicated().sum())
print("Portuguese:", portuguese_df.duplicated().sum())

# ==========================================
# 7. FINAL GRADE ANALYSIS
# ==========================================

print("\n6. FINAL GRADE ANALYSIS")

print("Minimum G3:", math_df["G3"].min())
print("Maximum G3:", math_df["G3"].max())
print("Average G3:", round(math_df["G3"].mean(), 2))

# ==========================================
# 8. PASS / FAIL CLASSIFICATION
# ==========================================

math_df["Result"] = np.where(
    math_df["G3"] >= 10,
    "Pass",
    "Fail"
)

print("\n7. PASS / FAIL DISTRIBUTION")

print(math_df["Result"].value_counts())

print("\nPass / Fail Percentage:")

print(
    math_df["Result"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\n" + "=" * 60)
print("DATASET INSPECTION COMPLETED!")
print("=" * 60)
