"""
Empirical check: does the jlens API respect a per-token 'strength'/'ablate'
override inside steerTokens items, or only the single body-level
steerStrength/steerAblate? Sends a minimal, cheap probe (num_completion_tokens
small) with per-item overrides that CONTRADICT the body-level default, so the
completion will differ visibly depending on which the API actually honors.
"""

import json
import sys
from pathlib import Path

import neuronpedia_jlens as npj

HERE = Path(__file__).resolve().parent

npj.API_KEY = npj.load_api_key()
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

units = npj.load_prompt_units(["exam"])
unit = [u for u in units if u["condition_id"] == "neutral_plain_thinkTrue" and u["turn"] == 1][0]

# body-level says strength=8 (strong push), but the single token carries its
# own "strength": -8 and "ablate": true -- if per-item overrides are honored,
# this should look like an ablation/negative-push result, not a strength=8 push.
steer = {
    "steerTokens": [{"token": "可以", "type": "LOGIT_LENS", "strength": -8, "ablate": True}],
    "steerLayers": list(range(30, 46)),
    "steerStrength": 8,
    "steerGeneratedTokens": False,
}
resp = npj.run_lens(unit["chat"], npj.DEFAULT_MODEL, unit["thinking"], top_n=5,
                     num_completion_tokens=60, steer=steer)
print("=== per-item override (strength=-8,ablate=True) vs body-level (strength=8) ===")
print(resp.get("done", {}).get("completion", "")[:400])
print()

# comparison: pure body-level strength=8, no per-item overrides at all
steer2 = {
    "steerTokens": [{"token": "可以", "type": "LOGIT_LENS"}],
    "steerLayers": list(range(30, 46)),
    "steerStrength": 8,
    "steerGeneratedTokens": False,
}
resp2 = npj.run_lens(unit["chat"], npj.DEFAULT_MODEL, unit["thinking"], top_n=5,
                      num_completion_tokens=60, steer=steer2)
print("=== plain body-level strength=8, no per-item fields ===")
print(resp2.get("done", {}).get("completion", "")[:400])
