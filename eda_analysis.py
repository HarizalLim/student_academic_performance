
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import pearsonr, chi2_contingency

# ==========================================
# 1. LOAD AND PREPARE DATA
# ==========================================

df = pd.read_csv("Dataset/Student-mat.csv", sep=";")

df["Result"] = np.where(df["G3"] >= 10, "Pass", "Fail")

print("=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# ==========================================
# 2. PASS/FAIL BY STUDY TIME
# ==========================================

print("\n1. PASS/FAIL BY STUDY TIME")

study_analysis = pd.crosstab(
    df["studytime"],
    df["Result"],
    normalize="index"
) * 100

print(study_analysis.round(2))

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="studytime",
    hue="Result",
    hue_order=["Pass", "Fail"]
)

plt.title("Student Performance by Study Time")
plt.xlabel("Study Time Category")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.savefig("study_time_analysis.png", dpi=150)
plt.show()

# ==========================================
# 3. PASS/FAIL BY ABSENCES
# ==========================================

print("\n2. ABSENCES ANALYSIS")

print(df.groupby("Result")["absences"].describe())

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Result",
    y="absences",
    order=["Pass", "Fail"]
)

plt.title("Absences by Academic Result")
plt.tight_layout()
plt.savefig("absences_analysis.png", dpi=150)
plt.show()

# ==========================================
# 4. IQR OUTLIER DETECTION
# ==========================================

print("\n3. IQR OUTLIER DETECTION")

Q1 = df["absences"].quantile(0.25)
Q3 = df["absences"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = df[
    (df["absences"] < lower_bound) |
    (df["absences"] > upper_bound)
]

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower Bound:", lower_bound)
print("Upper Bound:", upper_bound)
print("Number of outliers:", len(outliers))

# ==========================================
# 5. PASS/FAIL BY PAST FAILURES
# ==========================================

print("\n4. PAST FAILURES ANALYSIS")

failure_analysis = pd.crosstab(
    df["failures"],
    df["Result"],
    normalize="index"
) * 100

print(failure_analysis.round(2))

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="failures",
    hue="Result",
    hue_order=["Pass", "Fail"]
)

plt.title("Academic Result by Previous Failures")
plt.xlabel("Number of Previous Failures")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.savefig("past_failures_analysis.png", dpi=150)
plt.show()

# ==========================================
# 6. PEARSON CORRELATION
# ==========================================

print("\n5. PEARSON CORRELATION WITH G3")

for column in ["studytime", "absences", "failures", "G1", "G2"]:
    r, p = pearsonr(df[column], df["G3"])

    print(
        f"{column}: "
        f"Correlation = {r:.3f}, "
        f"P-value = {p:.4f}"
    )

# ==========================================
# 7. CHI-SQUARE TEST
# ==========================================

print("\n6. CHI-SQUARE TEST")

categorical_features = [
    "sex",
    "address",
    "internet",
    "higher",
    "schoolsup",
    "famsup"
]

for column in categorical_features:

    table = pd.crosstab(df[column], df["Result"])

    chi2, p, dof, expected = chi2_contingency(table)

    print(
        f"{column}: "
        f"Chi-square = {chi2:.3f}, "
        f"P-value = {p:.4f}"
    )

    if p < 0.05:
        print("Significant association found.")
    else:
        print("No statistically significant association.")

print("\n" + "=" * 60)
print("EDA COMPLETED!")
print("=" * 60)
