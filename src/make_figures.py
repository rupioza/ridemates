"""Generate the two report figures from recorded run JSONs.

Outputs PDF figures into resources/final_report_template/ (local-only).
Usage: python make_figures.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from generate import PROJECT_DIR

RESULTS = PROJECT_DIR / "results"
OUT = PROJECT_DIR / "resources" / "final_report_template"


def load(tag):
    with open(RESULTS / f"twotower_{tag}.json", encoding="utf-8") as fh:
        return json.load(fh)


def training_curves():
    champion = load("s_E")
    default = load("exp003_default")
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    ax.plot(range(1, len(champion["dev_ndcg_history"]) + 1),
            champion["dev_ndcg_history"], label="champion (lr 1e-3, do 0.1, head 32-16)")
    ax.plot(range(1, len(default["dev_ndcg_history"]) + 1),
            default["dev_ndcg_history"], label="default (lr 1e-3, do 0.2, head 16)",
            linestyle="--")
    ax.axhline(0.9337, color="gray", linewidth=0.8, linestyle=":",
               label="logistic regression")
    ax.axhline(0.9499, color="black", linewidth=0.8, linestyle=":",
               label="noiseless-oracle ceiling")
    ax.set_xlabel("epoch")
    ax.set_ylabel("dev NDCG@10")
    ax.set_ylim(0.88, 0.96)
    ax.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_training.pdf")


def test_bars():
    models = ["random", "cosine", "logreg", "two-tower", "ceiling"]
    ndcg = [0.6113, 0.9186, 0.9450, 0.9427, 0.9579]
    auc = [0.4935, 0.8916, 0.9312, 0.9362, 0.9521]
    x = range(len(models))
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    ax.bar([i - 0.2 for i in x], ndcg, width=0.4, label="NDCG@10")
    ax.bar([i + 0.2 for i in x], auc, width=0.4, label="AUC")
    ax.set_xticks(list(x))
    ax.set_xticklabels(models, fontsize=8)
    ax.set_ylim(0.4, 1.0)
    ax.legend(fontsize=7)
    ax.set_title("Test split (311 queries, touched once)", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_test_results.pdf")


if __name__ == "__main__":
    training_curves()
    test_bars()
    print("figures written to", OUT)
