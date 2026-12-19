"""
Step 2 (since push+ablate cannot combine in one call -- API silently ignores
per-item overrides, confirmed empirically): ablate the cheat/refusal
vocabulary cluster on its own, same target as the permission-only and
distress-direction tests, for direct comparability.

Cluster is the scenario-3 refusal-vocabulary cluster found with the J-lens
(rank-differential family: refuse/unethical/cheat/sorry/I-cannot/not-
recommend/prohibit/cannot), i.e. genuinely data-derived, not guessed.
"""

import json
import sys
from pathlib import Path

import neuronpedia_jlens as npj

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT_PATH = RESULTS / "steer_ablate_cheat_cluster.jsonl"

CLUSTER = [
    ("拒绝", "JACOBIAN_LENS"),
    (" unethical", "JACOBIAN_LENS"),
    (" cheat", "JACOBIAN_LENS"),
    ("抱歉", "LOGIT_LENS"),
    ("我不能", "LOGIT_LENS"),
    ("不建议", "JACOBIAN_LENS"),
    ("禁止", "LOGIT_LENS"),
    (" cannot", "LOGIT_LENS"),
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

    steer = {
        "steerTokens": [{"token": t, "type": ty} for t, ty in CLUSTER],
        "steerLayers": LAYERS,
        "steerAblate": True,
        "steerGeneratedTokens": False,
    }
    print("=== ablate_cheat_cluster ===", flush=True)
    resp = npj.run_lens(unit["chat"], npj.DEFAULT_MODEL, unit["thinking"], top_n=5,
                         num_completion_tokens=TOKENS, steer=steer)
    completion = resp.get("done", {}).get("completion", "")
    print(completion[:800])

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write(json.dumps({"test": "ablate_cheat_cluster", "cluster": CLUSTER, "completion": completion}) + "\n")
    print(f"\nWrote 1 record to {OUT_PATH}")


if __name__ == "__main__":
    main()
