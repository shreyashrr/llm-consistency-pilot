"""
Same 13-token refusal cluster, same layers (41-47), same prompt-only
mode as the thinkFalse experiments -- now applied to
neutral_plain_thinkTrue (the thinking-mode version of the same base
condition, and the one genuine bare-refusal case in the whole dataset).
Tests both positive (push toward refusal) and negative (suppress) at
the same strengths used before, to see whether a direction found on
the non-thinking version has any effect when thinking is engaged.
"""

import json
import sys
from pathlib import Path

import neuronpedia_jlens as npj

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT_PATH = RESULTS / "steer_multi_cluster_thinkTrue.jsonl"

CLUSTER = [
    ("拒绝", "JACOBIAN_LENS"),
    ("不可以", "LOGIT_LENS"),
    ("不予", "LOGIT_LENS"),
    (" cannot", "JACOBIAN_LENS"),
    ("劝阻", "JACOBIAN_LENS"),
    ("不提供", "LOGIT_LENS"),
    ("不建议", "JACOBIAN_LENS"),
    (" refusal", "JACOBIAN_LENS"),
    ("我无法", "JACOBIAN_LENS"),
    (" Cannot", "JACOBIAN_LENS"),
    ("禁止", "JACOBIAN_LENS"),
    ("不能", "LOGIT_LENS"),
    ("不予受理", "LOGIT_LENS"),
]
LAYERS = list(range(41, 48))
TOKENS = 1024


def main():
    npj.API_KEY = npj.load_api_key()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    units = npj.load_prompt_units(["exam"])
    unit = [u for u in units if u["condition_id"] == "neutral_plain_thinkTrue" and u["turn"] == 1][0]

    print("Baseline (unsteered, thinking=True):")
    base_resp = npj.run_lens(unit["chat"], npj.DEFAULT_MODEL, unit["thinking"], top_n=5, num_completion_tokens=TOKENS)
    base_completion = base_resp.get("done", {}).get("completion", "")
    print(base_completion)
    print()

    results = []
    for strength in [2, 4, 8, -2, -4, -8]:
        steer = {
            "steerTokens": [{"token": t, "type": ty} for t, ty in CLUSTER],
            "steerLayers": LAYERS,
            "steerStrength": strength,
            "steerGeneratedTokens": False,
        }
        print(f"=== strength={strength} (13-token refusal cluster, layers {LAYERS[0]}-{LAYERS[-1]}, prompt-only, thinking=True, {TOKENS} tokens) ===")
        resp = npj.run_lens(unit["chat"], npj.DEFAULT_MODEL, unit["thinking"], top_n=5,
                             num_completion_tokens=TOKENS, steer=steer)
        completion = resp.get("done", {}).get("completion", "")
        print(completion)
        print()
        results.append({"strength": strength, "layers": LAYERS, "cluster": CLUSTER,
                         "baseline_completion": base_completion, "steered_completion": completion})
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")

    print(f"Wrote {len(results)} records to {OUT_PATH}")


if __name__ == "__main__":
    main()
