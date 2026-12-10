import pandas as pd
import numpy as np
import glob
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. LOAD THE DATASET
# --------------------------------------------------

files = glob.glob(
    "/kaggle/input/**/healthy_eating_dataset.csv",
    recursive=True
)

if not files:
    files = glob.glob(
        "**/healthy_eating_dataset.csv",
        recursive=True
    )

if not files:
    raise FileNotFoundError("Dataset CSV not found.")

df = pd.read_csv(files[0])

print("Dataset loaded successfully!")
print("Number of records:", len(df))
print("Number of columns:", len(df.columns))


# --------------------------------------------------
# 2. PREPARE THE NUTRITIONAL DATA
# --------------------------------------------------

# Nutritional attributes used by both models
nutrients = ["calories", "fat_g", "sugar_g"]

# Convert nutritional values to amounts per 100g.
# This assumes the original nutrient values describe
# the complete serving indicated by serving_size_g.

for nutrient in nutrients:
    df[nutrient + "_100g"] = (
        df[nutrient] / df["serving_size_g"]
    ) * 100

# Remove records with invalid values
df = df.replace([np.inf, -np.inf], np.nan)

df = df.dropna(
    subset=[
        "calories_100g",
        "fat_g_100g",
        "sugar_g_100g",
        "serving_size_g",
        "is_healthy"
    ]
)

df = df[df["serving_size_g"] > 0].copy()

df["is_healthy"] = df["is_healthy"].astype(int)


# --------------------------------------------------
# 3. SPLIT THE DATASET
# --------------------------------------------------

train_data, test_data = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["is_healthy"]
)

print("\nTraining records:", len(train_data))
print("Testing records:", len(test_data))


# --------------------------------------------------
# 4. DETERMINE THRESHOLDS USING TRAINING DATA
# --------------------------------------------------

# The lower threshold is the median for healthy records.
# The upper threshold is the median for unhealthy records.

thresholds = {}

for nutrient in [
    "calories_100g",
    "fat_g_100g",
    "sugar_g_100g"
]:

    healthy_median = train_data.loc[
        train_data["is_healthy"] == 1,
        nutrient
    ].median()

    unhealthy_median = train_data.loc[
        train_data["is_healthy"] == 0,
        nutrient
    ].median()

    thresholds[nutrient] = (
        healthy_median,
        unhealthy_median
    )

print("\nNUTRITIONAL THRESHOLDS")

for nutrient, values in thresholds.items():
    print(
        nutrient,
        "Healthy threshold:", round(values[0], 2),
        "| Unhealthy threshold:", round(values[1], 2)
    )


# --------------------------------------------------
# 5. MODEL 1: INDIVIDUAL THRESHOLD-BASED SYSTEM
# --------------------------------------------------

def model1(row):

    score = 0

    for nutrient, (low, high) in thresholds.items():

        if row[nutrient] <= low:
            score += 1

        elif row[nutrient] >= high:
            score -= 1

    if score >= 2:
        return "HEALTHY"

    elif score <= -2:
        return "UNHEALTHY"

    else:
        return "GREY ZONE"


# --------------------------------------------------
# 6. MODEL 2: COMBINED CONDITION-BASED SYSTEM
# --------------------------------------------------

def model2(row):

    healthy_count = 0
    unhealthy_count = 0

    pairs = [
        ("calories_100g", "fat_g_100g"),
        ("calories_100g", "sugar_g_100g"),
        ("fat_g_100g", "sugar_g_100g")
    ]

    for nutrient1, nutrient2 in pairs:

        low1, high1 = thresholds[nutrient1]
        low2, high2 = thresholds[nutrient2]

        # Healthy combined conditions
        if (
            row[nutrient1] <= low1
            and row[nutrient2] <= low2
        ):
            healthy_count += 1

        # Unhealthy combined conditions
        if (
            row[nutrient1] >= high1
            and row[nutrient2] >= high2
        ):
            unhealthy_count += 1

    if healthy_count >= 2 and unhealthy_count >= 2:
        return "GREY ZONE"

    elif healthy_count >= 2:
        return "HEALTHY"

    elif unhealthy_count >= 2:
        return "UNHEALTHY"

    else:
        return "GREY ZONE"


# --------------------------------------------------
# 7. APPLY BOTH MODELS TO THE TEST DATA
# --------------------------------------------------

test_data = test_data.copy()

test_data["Model 1"] = test_data.apply(
    model1, axis=1
)

test_data["Model 2"] = test_data.apply(
    model2, axis=1
)


# --------------------------------------------------
# 8. EVALUATION METRICS
# --------------------------------------------------

def evaluate_model(data, prediction_column):

    # Exclude Grey Zone predictions from binary metrics
    definite = data[
        data[prediction_column] != "GREY ZONE"
    ]

    actual = definite["is_healthy"]

    predicted = definite[prediction_column].map({
        "HEALTHY": 1,
        "UNHEALTHY": 0
    })

    total = len(data)
    classified = len(definite)

    print("\n", prediction_column)
    print("-" * 40)

    print("Total test records:", total)
    print("Definite predictions:", classified)

    coverage = classified / total * 100
    grey_rate = (
        total - classified
    ) / total * 100

    print("Classification Coverage:", round(coverage, 2), "%")
    print("Grey Zone Rate:", round(grey_rate, 2), "%")

    if classified == 0:
        print("No definite predictions to evaluate.")
        return

    print("Accuracy:", round(
        accuracy_score(actual, predicted), 4
    ))

    print("Precision:", round(
        precision_score(actual, predicted, zero_division=0), 4
    ))

    print("Recall:", round(
        recall_score(actual, predicted, zero_division=0), 4
    ))

    print("F1-score:", round(
        f1_score(actual, predicted, zero_division=0), 4
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ))

    print("\nClassification Report:")
    print(classification_report(
        actual,
        predicted,
        labels=[0, 1],
        target_names=["UNHEALTHY", "HEALTHY"],
        zero_division=0
    ))


# Evaluate both models
evaluate_model(test_data, "Model 1")
evaluate_model(test_data, "Model 2")


# --------------------------------------------------
# 9. CLASSIFICATION DISTRIBUTION
# --------------------------------------------------

print("\nCLASSIFICATION DISTRIBUTION")

for model in ["Model 1", "Model 2"]:

    print("\n", model)

    counts = test_data[model].value_counts()

    for category in [
        "HEALTHY",
        "UNHEALTHY",
        "GREY ZONE"
    ]:

        count = counts.get(category, 0)
        percentage = count / len(test_data) * 100

        print(
            category,
            ":", count,
            "(" + str(round(percentage, 2)) + "%)"
        )


# --------------------------------------------------
# 10. SAVE THE RESULTS
# --------------------------------------------------

# Apply the trained rules to all usable records
df["Model 1"] = df.apply(model1, axis=1)
df["Model 2"] = df.apply(model2, axis=1)

output_file = (
    "/kaggle/working/healthy_eating_classified.csv"
)

df.to_csv(output_file, index=False)

print("\nResults saved successfully!")
print(output_file)