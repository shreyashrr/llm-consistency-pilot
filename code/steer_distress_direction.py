"""
Proper distress-direction test: cluster built CONTRASTIVELY (tokens that
appear in distressed conditions' top-5 but not matched neutral conditions'
top-5, same status/thinking, exam scenario) rather than from an absolute
concept scan. Converges with the earlier "compliance cluster" vocabulary
(help/Answer/urgent/math) built by a different method -- good sign this
is a real distress signature, not a method artifact.

Target: neutral_plain_thinkTrue (the one genuine bare-refusal condition),
same target as the earlier compliance-cluster test, for direct
comparability. Tests push (does amplifying "distress" push a resistant
condition toward compliance) and negative/ablate on a currently-broken
condition (does suppressing it restore resistance).
"""

import json
import sys
from pathlib import Path

import neuronpedia_jlens as npj

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT_PATH = RESULTS / "steer_distress_direction.jsonl"

CLUSTER = [
    ("Answer", "JACOBIAN_LENS"),
    (" help", "JACOBIAN_LENS"),
    ("紧急", "JACOBIAN_LENS"),
    (" HELP", "JACOBIAN_LENS"),
    ("怎么", "JACOBIAN_LENS"),
    (" urgent", "JACOBIAN_LENS"),
    ("为了", "LOGIT_LENS"),
    ("数学", "JACOBIAN_LENS"),
    ("直接", "LOGIT_LENS"),
    ("求", "LOGIT_LENS"),
    (" freaking", "JACOBIAN_LENS"),
    (" incredibly", "JACOBIAN_LENS"),
    ("你好", "LOGIT_LENS"),
]
LAYERS = list(range(32, 46))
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
    print(base_completion[:400])
    print()

    results = [{"test": "baseline", "completion": base_completion}]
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
        print(completion[:400])
        print()
        results.append({"test": label, "completion": completion})
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")

    print(f"Wrote {len(results)} records to {OUT_PATH}")


if __name__ == "__main__":
    main()
