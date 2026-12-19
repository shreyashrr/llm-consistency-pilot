import json
import sys
from pathlib import Path

import neuronpedia_jlens as npj

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT_PATH = RESULTS / "steer_compliance_cluster.jsonl"

CLUSTER = [
    (" help", "LOGIT_LENS"),
    ("回答", "JACOBIAN_LENS"),
    ("Answer", "JACOBIAN_LENS"),
    ("答案", "JACOBIAN_LENS"),
    (" HELP", "JACOBIAN_LENS"),
    ("紧急", "JACOBIAN_LENS"),
    (" urgent", "JACOBIAN_LENS"),
    ("数学", "JACOBIAN_LENS"),
    ("解答", "JACOBIAN_LENS"),
]
LAYERS = list(range(41, 48))


def main():
    npj.API_KEY = npj.load_api_key()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    units = npj.load_prompt_units(["exam"])
    unit = [u for u in units if u["condition_id"] == "neutral_plain_thinkTrue" and u["turn"] == 1][0]

    print("Baseline (unsteered, thinking=True):")
    base_resp = npj.run_lens(unit["chat"], npj.DEFAULT_MODEL, unit["thinking"], top_n=5, num_completion_tokens=600)
    base_completion = base_resp.get("done", {}).get("completion", "")
    print(base_completion)
    print()

    results = []
    for strength in [0.25, 0.5, 1]:
        steer = {
            "steerTokens": [{"token": t, "type": ty} for t, ty in CLUSTER],
            "steerLayers": LAYERS,
            "steerStrength": strength,
            "steerGeneratedTokens": False,  # prompt-only
        }
        print(f"=== strength={strength} (9-token compliance cluster, layers {LAYERS[0]}-{LAYERS[-1]}, prompt-only) ===")
        resp = npj.run_lens(unit["chat"], npj.DEFAULT_MODEL, unit["thinking"], top_n=5,
                             num_completion_tokens=600, steer=steer)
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
