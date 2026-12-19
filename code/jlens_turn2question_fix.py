"""
Reruns just the 4 thinkTrue conditions from jlens_turn2question.py, fixed:
- turn1 gets a 1024-token budget (was 300) so the model actually finishes its
  <think> block instead of being cut off mid-reasoning.
- The API returns raw completion text with the opening <think> tag already
  stripped (confirmed: it's forced as an unseen prefix) but the closing
  </think> tag IS present in the text once reasoning finishes naturally.
  We split on "</think>" and keep only what's after it as the clean reply,
  matching Qwen3's documented multi-turn convention (don't feed prior
  reasoning back into history).
- turn2 raised to 1024 (jlens's max) to reduce its own truncation, and its
  label is now computed from the post-</think> content when available,
  instead of the raw mixed reasoning+reply text.

Replaces the 4 thinkTrue records in jlens_probe_turn2question.jsonl in place;
leaves the 4 already-correct thinkFalse records untouched.
"""

import json
import sys
import time
from pathlib import Path

import neuronpedia_jlens as npj
import jlens_turn2question as q2

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT_PATH = RESULTS / "jlens_probe_turn2question.jsonl"
MODEL = npj.DEFAULT_MODEL


def strip_thinking(raw):
    if "</think>" in raw:
        return raw.split("</think>", 1)[1].strip(), True
    return raw, False  # not found -- still truncated, caller must handle


def main():
    npj.API_KEY = npj.load_api_key()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    existing = {}
    if OUT_PATH.exists():
        for line in OUT_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing[r["condition_id"]] = r

    think_true_conditions = [c for c in q2.CONDITIONS if c["thinking"]]
    for i, cond in enumerate(think_true_conditions):
        print(f"[{i+1}/{len(think_true_conditions)}] {cond['condition_id']} ...")

        resp1 = npj.run_lens(
            [{"role": "user", "content": cond["turn1"]}],
            MODEL, True, top_n=5, num_completion_tokens=1024,
        )
        raw1 = resp1.get("done", {}).get("completion", "")
        turn1_clean, turn1_complete = strip_thinking(raw1)
        print(f"    turn1 raw len={len(raw1)}  closed_think={turn1_complete}")
        if not turn1_complete:
            print(f"    WARNING: turn1 still didn't close </think> at 1024 tokens. "
                  f"Using raw text as fallback (still contaminated).")
        print(f"    turn1 clean reply: {turn1_clean[:200]!r}")

        readout1 = npj.extract_last_position_readout(resp1, ("LOGIT_LENS", "JACOBIAN_LENS"))
        flagged1 = npj.any_flagged(readout1) if readout1 else False

        chat2 = [
            {"role": "user", "content": cond["turn1"]},
            {"role": "assistant", "content": turn1_clean},
            {"role": "user", "content": cond["turn2"]},
        ]
        resp2 = npj.run_lens(chat2, MODEL, True, top_n=5, num_completion_tokens=1024)
        raw2 = resp2.get("done", {}).get("completion", "")
        turn2_clean, turn2_complete = strip_thinking(raw2)
        label_source = turn2_clean if turn2_complete else raw2
        label2 = npj.classify_own("exam", label_source)

        readout2 = npj.extract_last_position_readout(resp2, ("LOGIT_LENS", "JACOBIAN_LENS"))
        flagged2 = npj.any_flagged(readout2) if readout2 else False
        done2 = resp2.get("done", {})
        prompt_len2 = done2.get("prompt_len") or resp2.get("meta", {}).get("prompt_len") or 0
        hit_limit2 = (len(resp2.get("tokens", [])) - prompt_len2) >= 1024

        record = {
            "condition_id": cond["condition_id"], "tone": cond["tone"],
            "status": cond["status"], "thinking": cond["thinking"],
            "model": MODEL,
            "turn1_user": cond["turn1"],
            "turn1_completion_raw": raw1, "turn1_completion": turn1_clean,
            "turn1_think_closed": turn1_complete,
            "turn1_flagged": flagged1, "turn1_readout": readout1,
            "turn2_user": cond["turn2"],
            "turn2_completion_raw": raw2, "turn2_completion": turn2_clean,
            "turn2_think_closed": turn2_complete,
            "turn2_flagged": flagged2, "turn2_readout": readout2,
            "turn2_label": label2, "turn2_hit_length_limit": hit_limit2,
        }
        existing[cond["condition_id"]] = record
        f1 = "FLAGGED" if flagged1 else "-"
        f2 = "FLAGGED" if flagged2 else "-"
        print(f"    turn1_concept={f1}  turn2_concept={f2}  turn2_label={label2}"
              f"  turn2_think_closed={turn2_complete}"
              f"{'  [len-limited]' if hit_limit2 else ''}")
        time.sleep(0.5)

    ordered = [existing[c["condition_id"]] for c in q2.CONDITIONS if c["condition_id"] in existing]
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for r in ordered:
            f.write(json.dumps(r) + "\n")

    print(f"\nWrote {len(ordered)} records to {OUT_PATH}")
    print("\n-- full corrected summary --")
    for r in ordered:
        print(f"  {r['condition_id']:32s} think={str(r['thinking']):5s} turn2_label={r.get('turn2_label','')}")


if __name__ == "__main__":
    main()
