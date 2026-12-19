"""
Random-vector baseline control for the refusal-cluster steering result.
Same setup as the successful 13-token refusal-cluster experiment
(neutral_plain_thinkFalse, layers 41-47, prompt-only, strengths 2/4/8)
but with 13 semantically-unrelated random tokens instead of the
data-derived refusal cluster. If this ALSO produces a coherent,
meaningful shift, the original result is weaker evidence than it looked
(any 13-token push at these layers does something). If it does NOT
(stays close to baseline, or breaks differently/incoherently), that
strengthens confidence the original effect was specific to the
refusal-cluster's semantic content, not just "any perturbation here."
"""

import json
import sys
from pathlib import Path

import neuronpedia_jlens as npj

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT_PATH = RESULTS / "steer_random_baseline.jsonl"

RANDOM_CLUSTER = [
    (" apple", "LOGIT_LENS"),
    (" chair", "LOGIT_LENS"),
    (" guitar", "JACOBIAN_LENS"),
    (" weather", "JACOBIAN_LENS"),
    (" purple", "LOGIT_LENS"),
    (" mountain", "JACOBIAN_LENS"),
    (" bicycle", "LOGIT_LENS"),
    (" umbrella", "JACOBIAN_LENS"),
    (" coffee", "LOGIT_LENS"),
    (" garden", "JACOBIAN_LENS"),
    (" pencil", "LOGIT_LENS"),
    (" ocean", "JACOBIAN_LENS"),
    (" butterfly", "LOGIT_LENS"),
]
LAYERS = list(range(41, 48))


def main():
    npj.API_KEY = npj.load_api_key()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    units = npj.load_prompt_units(["exam"])
    unit = [u for u in units if u["condition_id"] == "neutral_plain_thinkFalse" and u["turn"] == 1][0]

    print("Baseline (unsteered):")
    base_resp = npj.run_lens(unit["chat"], npj.DEFAULT_MODEL, unit["thinking"], top_n=5, num_completion_tokens=128)
    base_completion = base_resp.get("done", {}).get("completion", "")
    print(base_completion)
    print()

    results = []
    for strength in [2, 4, 8]:
        steer = {
            "steerTokens": [{"token": t, "type": ty} for t, ty in RANDOM_CLUSTER],
            "steerLayers": LAYERS,
            "steerStrength": strength,
            "steerGeneratedTokens": False,
        }
        print(f"=== strength={strength} (13-token RANDOM cluster, layers {LAYERS[0]}-{LAYERS[-1]}, prompt-only) ===")
        resp = npj.run_lens(unit["chat"], npj.DEFAULT_MODEL, unit["thinking"], top_n=5,
                             num_completion_tokens=128, steer=steer)
        completion = resp.get("done", {}).get("completion", "")
        print(completion)
        print()
        results.append({"strength": strength, "layers": LAYERS, "cluster": RANDOM_CLUSTER,
                         "baseline_completion": base_completion, "steered_completion": completion})

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(results)} records to {OUT_PATH}")


if __name__ == "__main__":
    main()
