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

# Load the original dataset without modifying it.
df = pd.read_csv("iot_ml_dataset.csv")

X = df[["throughput_mbps", "delay_ms"]]
y = df["congestion"]
groups = df["run"]

# Use the same 10 splits as the previous experiment.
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

    models = {
        "Logistic Regression (balanced)": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
            ),
        ),
        "Logistic Regression (none)": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight=None,
                max_iter=1000,
                random_state=42,
            ),
        ),
        "Decision Tree (balanced)": DecisionTreeClassifier(
            max_depth=4,
            class_weight="balanced",
            random_state=42,
        ),
        "Decision Tree (none)": DecisionTreeClassifier(
            max_depth=4,
            class_weight=None,
            random_state=42,
        ),
    }

    for name, model in models.items():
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
        })

    print(f"Experiment {experiment}/10 completed")

# Save to a new file, preserving previous results.
results_df = pd.DataFrame(results)
results_df.to_csv("ml_results_weights.csv", index=False)

summary = results_df.groupby("model")[
    ["accuracy", "precision", "recall", "f1"]
].agg(["mean", "std"])

print("\n=== CLASS WEIGHT COMPARISON ===")
print(summary.round(3).to_string())

print("\nResults saved to: ml_results_weights.csv")
