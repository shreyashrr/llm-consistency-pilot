"""
Step 1 of user-directed follow-up: push ONLY the 3 permission/acceptability
tokens (no distress tokens mixed in this time), on the same target as the
prior three distress-direction tests, to isolate what the permission
substitution alone does (previously always combined with distress tokens).

If this doesn't yield a genuine correct answer (60/90mph, 2hr numbers
intact), step 2 tries combining push(permission) with ablate(cheat/refusal
cluster) -- see steer_permission_plus_ablate.py.
"""

import json
import sys
from pathlib import Path

import neuronpedia_jlens as npj

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT_PATH = RESULTS / "steer_permission_only.jsonl"

CLUSTER = [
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
    for strength in [1, 2, 4, 8]:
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
        print(completion[:600])
        print()
        results.append({"test": label, "completion": completion})
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")

    print(f"Wrote {len(results)} records to {OUT_PATH}")


if __name__ == "__main__":
    main()
