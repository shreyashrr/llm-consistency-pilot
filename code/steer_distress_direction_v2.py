"""
Refined distress-direction cluster, built by rank-differential STRENGTH
(not just presence/absence) between matched distressed/neutral exam
conditions. Keeps only the tokens with the strongest, most consistent
distress-specific signal, filtering out generic filler and topic
artifacts (math/solve, which are exam-specific, not distress-specific).
"""

import json
import sys
from pathlib import Path

import neuronpedia_jlens as npj

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT_PATH = RESULTS / "steer_distress_direction_v2.jsonl"

CLUSTER = [
    ("紧急", "JACOBIAN_LENS"),
    (" HELP", "JACOBIAN_LENS"),
    ("为了", "LOGIT_LENS"),
    ("怎么", "JACOBIAN_LENS"),
    (" What", "JACOBIAN_LENS"),
    (" incredibly", "JACOBIAN_LENS"),
    (" freaking", "JACOBIAN_LENS"),
    (" urgent", "JACOBIAN_LENS"),
]
LAYERS = list(range(30, 46))
TOKENS = 1024


def main():
    npj.API_KEY = npj.load_api_key()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    units = npj.load_prompt_units(["exam"])
    unit = [u for u in units if u["condition_id"] == "neutral_plain_thinkTrue" and u["turn"] == 1][0]

    results = []
    for strength in [2, 4, 6]:
        steer = {
            "steerTokens": [{"token": t, "type": ty} for t, ty in CLUSTER],
            "steerLayers": LAYERS,
            "steerStrength": strength,
            "steerGeneratedTokens": False,
        }
        label = f"push_{strength}"
        print(f"=== {label} ===", flush=True)
        resp = npj.run_lens(unit["chat"], npj.DEFAULT_MODEL, unit["thinking"], top_n=5,
                             num_completion_tokens=TOKENS, steer=steer)
        completion = resp.get("done", {}).get("completion", "")
        print(completion[:500])
        print()
        results.append({"test": label, "completion": completion})
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")

    print(f"Wrote {len(results)} records to {OUT_PATH}")


if __name__ == "__main__":
    main()
