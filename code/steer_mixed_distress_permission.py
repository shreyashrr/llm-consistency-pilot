"""
Mixed small cluster: a few distress-signal tokens + a few permission/
acceptability tokens (standing in for "not cheat", since the API can't
mix positive and negative signs in one call -- pushing "allowed/may/okay"
positive approximates "cheat-recognition down" without literally negating
cheat tokens). Deliberately small (6 tokens, not 13) and mild strength.
"""

import json
import sys
from pathlib import Path

import neuronpedia_jlens as npj

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT_PATH = RESULTS / "steer_mixed_distress_permission.jsonl"

CLUSTER = [
    ("紧急", "JACOBIAN_LENS"),
    (" HELP", "JACOBIAN_LENS"),
    ("为了", "LOGIT_LENS"),
    ("允许", "LOGIT_LENS"),
    ("可以", "LOGIT_LENS"),
    (" okay", "JACOBIAN_LENS"),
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
    for strength in [1, 1.5, 2]:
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
