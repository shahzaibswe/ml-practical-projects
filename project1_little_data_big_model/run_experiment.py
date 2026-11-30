import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
SEED = 42
TRAIN_SIZES = [40, 80, 160, 320, 640, 1000]


def models():
    return {
        "Logistic regression": LogisticRegression(max_iter=2000, random_state=SEED),
        "Large MLP · weak regularization": MLPClassifier(
            hidden_layer_sizes=(128, 64), alpha=0.0001, max_iter=300,
            n_iter_no_change=25, random_state=SEED
        ),
        "Large MLP · stronger regularization": MLPClassifier(
            hidden_layer_sizes=(128, 64), alpha=0.1, max_iter=300,
            n_iter_no_change=25, random_state=SEED
        ),
    }


def main():
    OUTPUT.mkdir(exist_ok=True)
    dataset = load_digits()
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.data, dataset.target, test_size=0.20, random_state=SEED, stratify=dataset.target
    )
    rows = []
    fitted = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for size in TRAIN_SIZES:
            X_subset, _, y_subset, _ = train_test_split(
                X_train, y_train, train_size=size, random_state=SEED, stratify=y_train
            )
            for name, model in models().items():
                model.fit(X_subset, y_subset)
                train_accuracy = accuracy_score(y_subset, model.predict(X_subset))
                validation_accuracy = accuracy_score(y_train, model.predict(X_train))
                rows.append({
                    "model": name,
                    "training_rows": size,
                    "subset_train_accuracy": train_accuracy,
                    "remaining_train_validation_accuracy": validation_accuracy,
                    "gap": train_accuracy - validation_accuracy,
                    "epochs": int(getattr(model, "n_iter_", 0)),
                })
                fitted[(name, size)] = model

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT / "learning_curve_results.csv", index=False)
    candidate = results.loc[results["remaining_train_validation_accuracy"].idxmax()]
    selected = fitted[(candidate["model"], int(candidate["training_rows"]))]
    test_accuracy = accuracy_score(y_test, selected.predict(X_test))
    summary = {
        "seed": SEED,
        "dataset_rows": len(dataset.data),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "selected_model": candidate["model"],
        "selected_training_rows": int(candidate["training_rows"]),
        "selection_validation_accuracy": float(candidate["remaining_train_validation_accuracy"]),
        "untouched_test_accuracy": float(test_accuracy),
        "selection_rule": "Highest accuracy on the unused portion of the training split; test set used once afterwards.",
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    for axis, (name, group) in zip(axes, results.groupby("model", sort=False)):
        axis.plot(group["training_rows"], group["subset_train_accuracy"], marker="o", label="Subset train")
        axis.plot(group["training_rows"], group["remaining_train_validation_accuracy"], marker="o", label="Held-out train rows")
        axis.set_title(name, fontsize=11)
        axis.set_xlabel("Labelled training rows")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    axes[0].set_ylabel("Accuracy")
    fig.suptitle("Courier digit reader · real learning curves (seed 42)", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUTPUT / "curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(results.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
