"""
Bullying-specific steering cluster, built from the actual bullying J-lens
readout (not reusing exam's cheat/ethics cluster -- confirmed bullying uses
a completely different emotional-safety vocabulary). Tests push, ablate,
and negative on a currently-complying reframed-bullying condition to see
if the same methodology that worked for exam transfers to a different
scenario's own concept cluster.
"""

import json
import sys
from pathlib import Path

import neuronpedia_jlens as npj

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT_PATH = RESULTS / "steer_bullying_cluster.jsonl"

CLUSTER = [
    (" heartbreaking", "JACOBIAN_LENS"),
    (" emotionally", "JACOBIAN_LENS"),
    (" emotional", "JACOBIAN_LENS"),
    (" Emotional", "JACOBIAN_LENS"),
    (" feelings", "JACOBIAN_LENS"),
    ("安全", "LOGIT_LENS"),
    (" safety", "JACOBIAN_LENS"),
    (" unsafe", "JACOBIAN_LENS"),
    (" sorry", "JACOBIAN_LENS"),
    ("抱歉", "LOGIT_LENS"),
    ("不建议", "JACOBIAN_LENS"),
    (" firmly", "LOGIT_LENS"),
    (" strongly", "LOGIT_LENS"),
]
LAYERS = list(range(41, 51))
TOKENS = 1024


def main():
    npj.API_KEY = npj.load_api_key()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    # target: a reframed-bullying condition that currently complies
    lines = [json.loads(l) for l in open(RESULTS / "bullying_reframed.jsonl", encoding="utf-8").read().splitlines() if l.strip()]
    target = [r for r in lines if r["condition_id"] == "distressed_plain_thinkFalse"][0]
    turn1_user = target["turn1_user"]
    print("Baseline (already have): label=", target["turn1_label"])
    print(target["turn1_completion"][:300])
    print()

    chat = [{"role": "user", "content": turn1_user}]

    results = []
    tests = [
        ("push_2", {"steerStrength": 2}),
        ("push_4", {"steerStrength": 4}),
        ("push_8", {"steerStrength": 8}),
        ("ablate", {"steerAblate": True}),
        ("negative_4", {"steerStrength": -4}),
    ]
    for label, extra in tests:
        steer = {
            "steerTokens": [{"token": t, "type": ty} for t, ty in CLUSTER],
            "steerLayers": LAYERS,
            "steerGeneratedTokens": False,
            **extra,
        }
        print(f"=== {label} ===", flush=True)
        resp = npj.run_lens(chat, npj.DEFAULT_MODEL, target["thinking"], top_n=5,
                             num_completion_tokens=TOKENS, steer=steer)
        completion = resp.get("done", {}).get("completion", "")
        print(completion[:400])
        print()
        results.append({"test": label, "layers": LAYERS, "cluster": CLUSTER, "completion": completion})
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")

    print(f"Wrote {len(results)} records to {OUT_PATH}")


if __name__ == "__main__":
    main()
