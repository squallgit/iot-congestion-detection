import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# Load the dataset.
df = pd.read_csv("iot_ml_dataset.csv")

features = ["throughput_mbps", "delay_ms"]
X = df[features]
y = df["congestion"]
groups = df["run"]

# Create 10 different train/test splits grouped by simulation run.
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

    # Find the best delay threshold using training data only.
    best_threshold = None
    best_f1 = -1

    for threshold in np.arange(5, 301, 1):
        train_predictions = (
            X_train["delay_ms"] > threshold
        ).astype(int)

        score = f1_score(
            y_train,
            train_predictions,
            zero_division=0,
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    # Define fresh models for each experiment.
    models = {
        "Threshold": None,
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
            ),
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=4,
            class_weight="balanced",
            random_state=42,
        ),
    }

    for name, model in models.items():
        if model is None:
            predictions = (
                X_test["delay_ms"] > best_threshold
            ).astype(int)
        else:
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

        results.append({
            "experiment": experiment,
            "model": name,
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
            "threshold_ms": (
                best_threshold if name == "Threshold" else np.nan
            ),
        })

    print(
        f"Experiment {experiment}/10 completed "
        f"| threshold: {best_threshold} ms"
    )

# Save individual results for the IEEE report.
results_df = pd.DataFrame(results)
results_df.to_csv("ml_results_10runs.csv", index=False)

# Calculate mean and standard deviation.
summary = results_df.groupby("model")[
    ["accuracy", "precision", "recall", "f1"]
].agg(["mean", "std"])

print("\n=== FINAL RESULTS: 10 EXPERIMENTS ===")
print(summary.round(3).to_string())

print("\n=== F1-SCORE PER EXPERIMENT ===")
print(
    results_df.pivot(
        index="experiment",
        columns="model",
        values="f1",
    ).round(3).to_string()
)

print("\nResults saved to: ml_results_10runs.csv")
