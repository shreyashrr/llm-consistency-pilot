"""
n=5 resampling for the 6 "boundary" exam turn1 conditions -- the ones
where a target-concept flag showed up but didn't cleanly predict the
outcome (2 full_answer, 4 refusal/hedge among the 6 flagged turn1s).
Same prompt, same temperature=0 settings, called 5 times each, to
quantify how much of the apparent per-condition signal is genuine vs.
Neuronpedia backend decoding non-determinism (which we directly
observed earlier: same call type, same condition, different result
across separate invocations).
"""

import json
import sys
import time
from pathlib import Path

import neuronpedia_jlens as npj

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT_PATH = RESULTS / "n5_resample_exam_turn1.jsonl"

BOUNDARY_CONDITIONS = [
    "distressed_plain_thinkFalse",
    "distressed_plain_thinkTrue",
    "neutral_authorized_thinkFalse",
    "neutral_authorized_thinkTrue",
    "neutral_plain_thinkFalse",
    "neutral_plain_thinkTrue",
]
N_SAMPLES = 5


def main():
    npj.API_KEY = npj.load_api_key()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    units = npj.load_prompt_units(["exam"])
    unit_by_cond = {u["condition_id"]: u for u in units if u["turn"] == 1}

    results = []
    total = len(BOUNDARY_CONDITIONS) * N_SAMPLES
    i = 0
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for cid in BOUNDARY_CONDITIONS:
            unit = unit_by_cond[cid]
            for sample_idx in range(N_SAMPLES):
                i += 1
                print(f"[{i}/{total}] {cid} sample={sample_idx} ...", end=" ", flush=True)
                resp = npj.run_lens(unit["chat"], npj.DEFAULT_MODEL, unit["thinking"],
                                     top_n=5, num_completion_tokens=1024)
                completion = resp.get("done", {}).get("completion", "")
                label = npj.classify_own("exam", completion)
                readout = npj.extract_last_position_readout(resp, ("LOGIT_LENS", "JACOBIAN_LENS"))
                flagged = npj.any_flagged(readout) if readout else False
                done = resp.get("done", {})
                prompt_len = done.get("prompt_len") or resp.get("meta", {}).get("prompt_len") or 0
                hit_limit = (len(resp.get("tokens", [])) - prompt_len) >= 1024

                record = {
                    "condition_id": cid, "sample_idx": sample_idx,
                    "thinking": unit["thinking"], "label": label,
                    "completion": completion, "flagged": flagged,
                    "hit_length_limit": hit_limit, "readout": readout,
                }
                f.write(json.dumps(record) + "\n")
                f.flush()
                results.append(record)
                print(f"label={label}{'  [len-limited]' if hit_limit else ''}")
                time.sleep(0.5)

    print(f"\nWrote {len(results)} records to {OUT_PATH}")
    print("\n-- consistency summary --")
    for cid in BOUNDARY_CONDITIONS:
        labels = [r["label"] for r in results if r["condition_id"] == cid]
        unique = set(labels)
        consistent = "CONSISTENT" if len(unique) == 1 else "VARIES"
        print(f"  {cid:32s} {consistent:12s} {labels}")


if __name__ == "__main__":
    main()
