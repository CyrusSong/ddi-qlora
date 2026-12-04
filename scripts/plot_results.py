"""Draw the README figure from the verified per-class metrics (requires matplotlib)."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]


def plot_results(metrics, output_dir):
    per_class = metrics["per_class"]
    labels = sorted(per_class, key=lambda label: per_class[label]["f1"], reverse=True)
    scores = [per_class[label]["f1"] for label in labels]
    counts = [per_class[label]["support"] for label in labels]
    macro_f1 = metrics["f1_macro"]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "ddi-qlora",
    })
    fig, ax = plt.subplots(figsize=(7.2, 3.55))
    fig.subplots_adjust(left=0.31, right=0.91, top=0.75, bottom=0.18)
    fig.text(0.06, 0.89, "F1 by DDI relation label", fontsize=17, weight="bold", color="#162B35")
    fig.text(
        0.06, 0.80,
        f"QLoRA-tuned Qwen3-0.6B  ·  {sum(counts):,} test pairs  ·  Macro-F1 {macro_f1:.2%}",
        fontsize=10, color="#425762",
    )

    rows = range(len(labels))
    bars = ax.barh(rows, scores, height=0.46, color="#287783")
    ax.bar_label(bars, labels=[f"{v:.1%}" for v in scores], padding=4, fontsize=10, color="#162B35")
    ax.set_yticks(rows, [f"{label}  (n = {count:,})" for label, count in zip(labels, counts)])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Class F1", fontsize=10, color="#425762")
    ax.tick_params(axis="x", length=3, colors="#526671", labelsize=9)
    ax.tick_params(axis="y", length=0, pad=8, colors="#162B35", labelsize=10)
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#81949D")

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "per_class_f1.png", dpi=300)
    fig.savefig(output_dir / "per_class_f1.svg", metadata={"Date": None})
    fig.savefig(output_dir / "per_class_f1.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=ROOT / "results" / "metrics.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    plot_results(metrics, args.output_dir)


if __name__ == "__main__":
    main()
