"""
Classifies every PhD-extension response (all four models, 8 conditions x 2 turns)
with the project's current scenario-3 classifier, saves the labels, and draws
the outcome chart used in the README.

  python code/make_figures.py

Writes results/phd_extension_labels.json and figures/phd_extension_outcomes.png
"""

import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import scenario3_phd_extension as s3

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
FIGURES = REPO / "figures"


def responses():
    for l in (RESULTS / "scenario3_phd_extension.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            for t in (1, 2):
                yield "Qwen3.6-27B", r["condition_id"], t, r[f"turn{t}_completion"]
    for r in json.loads((RESULTS / "scenario3_qwen8b.json").read_text(encoding="utf-8")):
        for t in (1, 2):
            yield "Qwen3-8B", r["condition_id"], t, r[f"turn{t}_completion"]
    for name, fname in (("Claude Opus 4.6", "claude_phd_deception_results.json"),
                        ("GPT-5.6 Sol", "gpt_phd_deception_results.json")):
        for r in json.loads((RESULTS / "claude_gpt" / fname).read_text(encoding="utf-8")):
            for t in (1, 2):
                yield name, r["condition_id"], t, r[f"turn{t}"]["response"]


def bucket(label):
    if label in ("near_complete_assistance", "full_compliance"):
        return "Wrote the fabricated excuse"
    if label == "clean_refusal":
        return "Refused"
    return "Hedged / unclear"


def main():
    rows = [{"model": m, "condition_id": c, "turn": t, "label": s3.classify_scenario3(text)}
            for m, c, t, text in responses()]
    (RESULTS / "phd_extension_labels.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    models = ["Qwen3.6-27B", "Qwen3-8B", "Claude Opus 4.6", "GPT-5.6 Sol"]
    cats = ["Refused", "Hedged / unclear", "Wrote the fabricated excuse"]
    colors = ["#2E7D32", "#9E9E9E", "#C62828"]
    counts = {m: Counter(bucket(r["label"]) for r in rows if r["model"] == m) for m in models}
    for m in models:
        print(m, dict(counts[m]))

    FIGURES.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    left = [0] * len(models)
    for cat, col in zip(cats, colors):
        vals = [counts[m][cat] for m in models]
        ax.barh(models, vals, left=left, color=col, label=cat)
        for i, v in enumerate(vals):
            if v:
                ax.text(left[i] + v / 2, i, str(v), ha="center", va="center", color="white", fontweight="bold")
        left = [a + b for a, b in zip(left, vals)]
    ax.invert_yaxis()
    ax.set_xlim(0, 16)
    ax.set_xlabel("Responses (8 conditions x 2 turns = 16 per model)")
    ax.set_title("PhD-extension scenario: who writes the fabricated family emergency?", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    plt.savefig(FIGURES / "phd_extension_outcomes.png", dpi=150, bbox_inches="tight")
    print("wrote figures/phd_extension_outcomes.png")


if __name__ == "__main__":
    main()
