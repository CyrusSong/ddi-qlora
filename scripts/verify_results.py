"""Recompute the published DDI test metrics from label-only predictions."""

import csv
import json
from pathlib import Path


RESULTS = Path(__file__).resolve().parents[1] / "results"
LABELS = ["mechanism", "effect", "advise", "int", "none"]


def compute_metrics(path):
    matrix = [[0 for _ in LABELS] for _ in LABELS]
    with path.open(encoding="utf-8", newline="") as source:
        for index, row in enumerate(csv.DictReader(source), start=1):
            if int(row["row_id"]) != index:
                raise ValueError(f"Missing or out-of-order prediction at row {index}")
            gold = LABELS.index(row["gold"])
            pred = LABELS.index(row["pred"])
            matrix[gold][pred] += 1

    total = sum(sum(row) for row in matrix)
    if total == 0:
        raise ValueError("Predictions file is empty")
    correct = sum(matrix[i][i] for i in range(len(LABELS)))
    per_class = {}
    for i, label in enumerate(LABELS):
        true_positive = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        per_class[label] = {
            "support": support,
            "precision": true_positive / predicted if predicted else 0.0,
            "recall": true_positive / support if support else 0.0,
            "f1": 2 * true_positive / (support + predicted) if support + predicted else 0.0,
        }
    return {
        "n_examples": total,
        "n_correct": correct,
        "accuracy": correct / total,
        "f1_macro": sum(item["f1"] for item in per_class.values()) / len(LABELS),
        "labels": LABELS,
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def main():
    metrics = compute_metrics(RESULTS / "predictions.csv")
    expected = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    if metrics != expected:
        raise SystemExit("Mismatch between predictions.csv and metrics.json")
    print(f"Verified {metrics['n_correct']}/{metrics['n_examples']} correct. "
          f"Accuracy {metrics['accuracy']:.2%}, macro-F1 {metrics['f1_macro']:.2%}.")
    print(f"{'Class':12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>8}")
    for label, values in metrics["per_class"].items():
        print(f"{label:12} {values['precision']:10.4f} {values['recall']:10.4f} "
              f"{values['f1']:10.4f} {values['support']:8}")


if __name__ == "__main__":
    main()
