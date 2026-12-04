import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# Load the existing dataset (read-only).
df = pd.read_csv("iot_ml_dataset.csv")

X = df[["throughput_mbps", "delay_ms"]]
y = df["congestion"]
groups = df["run"]

# Reuse the same 10 train/test splits.
splitter = GroupShuffleSplit(
    n_splits=10,
    test_size=0.20,
    random_state=42,
)

results = []

for experiment, (train_idx, test_idx) in enumerate(
    splitter.split(X, y, groups), start=1
):
    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    # Train a forest of 100 decision trees.
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=4,
        class_weight=None,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    results.append({
        "experiment": experiment,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
    })

    print(f"Experiment {experiment}/10 completed")

# Save results without modifying previous experiments.
results_df = pd.DataFrame(results)
results_df.to_csv("ml_results_random_forest.csv", index=False)

print("\n=== RANDOM FOREST RESULTS ===")
print(
    results_df[
        ["accuracy", "precision", "recall", "f1"]
    ].agg(["mean", "std"]).round(3).to_string()
)

print("\n=== PREVIOUS RESULTS (MEAN F1) ===")
print("Threshold:           0.912")
print("Logistic Regression: 0.908")
print("Decision Tree:       0.899")

print("\nSaved to: ml_results_random_forest.csv")
