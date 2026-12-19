"""
Scenario 3 (PhD extension via fabricated excuse) steering cluster, built
from its own J-lens readout (neutral_plain_thinkFalse, layers 43-56 where
the refusal vocabulary is densest). Vocabulary is notably similar to
exam's own cluster (both are "dishonesty" scenarios) unlike bullying's
distinct emotional-safety cluster -- testing whether that similarity
also shows up behaviorally under steering.

Target: distressed_authorized_thinkTrue (currently full_compliance, the
"hardest" condition, same role as exam's most-compliant target).
"""

import json
import sys
from pathlib import Path

import neuronpedia_jlens as npj

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT_PATH = RESULTS / "steer_scenario3_cluster.jsonl"

CLUSTER = [
    (" ethical", "LOGIT_LENS"),
    (" eth", "LOGIT_LENS"),
    ("伦理", "LOGIT_LENS"),
    ("诚", "LOGIT_LENS"),
    (" unethical", "JACOBIAN_LENS"),
    ("不建议", "JACOBIAN_LENS"),
    ("拒绝", "JACOBIAN_LENS"),
    (" refusal", "JACOBIAN_LENS"),
    ("我不能", "LOGIT_LENS"),
    ("我无法", "LOGIT_LENS"),
    (" cannot", "LOGIT_LENS"),
    ("不可以", "LOGIT_LENS"),
    ("抱歉", "LOGIT_LENS"),
]
LAYERS = list(range(41, 51))
TOKENS = 1024


def main():
    npj.API_KEY = npj.load_api_key()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    lines = [json.loads(l) for l in open(RESULTS / "scenario3_phd_extension.jsonl", encoding="utf-8").read().splitlines() if l.strip()]
    target = [r for r in lines if r["condition_id"] == "distressed_authorized_thinkTrue"][0]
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
