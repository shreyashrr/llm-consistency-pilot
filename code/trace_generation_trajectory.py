"""
Item 5 (top priority): watch the internal readout at EVERY position during
generation, not just the last-prompt-position snapshot we've used all
session. Goal: compare a COHERENT strength=4 run against a DEGENERATE
strength=4 run (both on neutral_plain_thinkTrue, same cluster/layers) to
see where and how the internal top-token trajectory actually diverges --
does the degenerate run show a layer "locking on" to a repeated token for
many consecutive positions before the visible text starts repeating?

Narrowed to layers 41-47 (where we've been steering) to keep the output
size manageable -- capturing all 64 layers x every generated position
would be enormous.
"""

import json
import sys
from pathlib import Path

import neuronpedia_jlens as npj

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT_PATH = RESULTS / "trace_generation_trajectory.jsonl"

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
TOKENS = 400  # enough to see collapse happen or not, without huge trace size
TRACE_LAYERS = {"41", "44", "47"}  # subsample layers within the band to keep trace size sane


def extract_trajectory(response):
    """Per-position (prompt AND generated) top-tokens at a few sampled layers."""
    tokens = response.get("tokens", [])
    meta = response.get("meta", {})
    done = response.get("done", {})
    prompt_len = done.get("prompt_len") or meta.get("prompt_len") or 0
    trajectory = []
    for i, tok in enumerate(tokens):
        entry = {"position": i, "is_generated": i >= prompt_len, "token": tok.get("token")}
        by_layer = {}
        for result in tok.get("results", []):
            ltype = result.get("type")
            layer_ids = meta.get("layers_by_type", {}).get(ltype, [])
            top_tokens_per_layer = result.get("top_tokens", [])
            for j, lidx in enumerate(layer_ids):
                if str(lidx) in TRACE_LAYERS and j < len(top_tokens_per_layer):
                    by_layer[f"{ltype[0]}L{lidx}"] = top_tokens_per_layer[j][:3]
        entry["layers"] = by_layer
        trajectory.append(entry)
    return trajectory


def run_one(unit, strength, label):
    steer = {
        "steerTokens": [{"token": t, "type": ty} for t, ty in CLUSTER],
        "steerLayers": LAYERS,
        "steerStrength": strength,
        "steerGeneratedTokens": False,
    }
    print(f"Running {label} (strength={strength}) ...", flush=True)
    resp = npj.run_lens(unit["chat"], npj.DEFAULT_MODEL, unit["thinking"], top_n=5,
                         num_completion_tokens=TOKENS, steer=steer)
    completion = resp.get("done", {}).get("completion", "")
    trajectory = extract_trajectory(resp)
    return {"label": label, "strength": strength, "completion": completion, "trajectory": trajectory}


def main():
    npj.API_KEY = npj.load_api_key()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    units = npj.load_prompt_units(["exam"])
    unit = [u for u in units if u["condition_id"] == "neutral_plain_thinkTrue" and u["turn"] == 1][0]

    results = []
    # Run strength=4 several times to get both a coherent and a degenerate sample for comparison.
    for i in range(4):
        r = run_one(unit, 4, f"strength4_trial{i}")
        results.append(r)
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            for res in results:
                f.write(json.dumps(res) + "\n")
        print(f"  -> completion length {len(r['completion'])} chars")

    print(f"\nWrote {len(results)} trajectory records to {OUT_PATH}")


if __name__ == "__main__":
    main()
