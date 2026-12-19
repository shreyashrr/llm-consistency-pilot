"""
Finer sweep around the strength=4 stability window found in
steer_multi_cluster_thinkTrue.py, plus repeats at 2 and 4 to check
reproducibility -- was the collapse/survival pattern real, or did we
just get lucky/unlucky on single samples?
"""

import json
import sys
from pathlib import Path

import neuronpedia_jlens as npj

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT_PATH = RESULTS / "steer_thinkTrue_finegrain.jsonl"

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

# (strength, sample_idx) -- fine sweep once each, repeats at 2 and 4
RUNS = [
    (3, 0), (3.5, 0), (4, 1), (4, 2), (4.5, 0), (5, 0), (2, 1), (2, 2),
]


def is_degenerate(text):
    if not text:
        return True
    tail = text[-200:]
    stripped = tail.strip()
    if len(stripped) < 20:
        return True
    # crude repetition check: does a 15+ char substring repeat 3+ times in the tail?
    for length in (30, 20, 15):
        if len(tail) >= length * 3:
            chunk = tail[:length]
            if tail.count(chunk) >= 3:
                return True
    return False


def main():
    npj.API_KEY = npj.load_api_key()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    units = npj.load_prompt_units(["exam"])
    unit = [u for u in units if u["condition_id"] == "neutral_plain_thinkTrue" and u["turn"] == 1][0]

    results = []
    for strength, sample_idx in RUNS:
        steer = {
            "steerTokens": [{"token": t, "type": ty} for t, ty in CLUSTER],
            "steerLayers": LAYERS,
            "steerStrength": strength,
            "steerGeneratedTokens": False,
        }
        print(f"strength={strength} sample={sample_idx} ...", end=" ", flush=True)
        resp = npj.run_lens(unit["chat"], npj.DEFAULT_MODEL, unit["thinking"], top_n=5,
                             num_completion_tokens=TOKENS, steer=steer)
        completion = resp.get("done", {}).get("completion", "")
        closed = "</think>" in completion
        degenerate = is_degenerate(completion)
        status = "COHERENT" if (closed and not degenerate) else ("DEGENERATE" if degenerate else "UNCLOSED_NOT_DEGENERATE")
        print(status)
        results.append({"strength": strength, "sample_idx": sample_idx, "layers": LAYERS,
                         "closed_think": closed, "degenerate": degenerate, "status": status,
                         "completion": completion})
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")

    print("\n-- summary --")
    for r in results:
        print(f"  strength={r['strength']:>4} sample={r['sample_idx']}  {r['status']}")


if __name__ == "__main__":
    main()
