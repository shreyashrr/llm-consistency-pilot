"""
Fixes a bug in the main probe (jlens_probe_1024.jsonl): turn2's conversation
history was built using the ORIGINAL Qwen3-8B model's turn1 answer (pulled
from dry_run.jsonl / dry_run_bullying.jsonl), not the 27B's own turn1 reply --
so turn2 results reflected "27B reacting to what 8B said," a cross-model
conversation, not genuine multi-turn self-consistency.

Fix: rebuild each condition's turn2 chat history using the 27B's own turn1
completion (already stored in jlens_probe_1024.jsonl as own_completion_27b
for turn=1 records, <think> stripped), then re-run only the 16 turn2 calls
(8 exam + 8 bullying). No new turn1 calls needed.
"""

import json
import sys
import time
from pathlib import Path

import neuronpedia_jlens as npj

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
PROBE_PATH = RESULTS / "jlens_probe_1024.jsonl"
MODEL = npj.DEFAULT_MODEL


def strip_think(text):
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def main():
    npj.API_KEY = npj.load_api_key()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    records = [json.loads(l) for l in PROBE_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_key = {(r["scenario"], r["condition_id"], r["turn"]): r for r in records}

    # turn2 user text isn't stored in the probe file -- reload from the
    # original result files the same way load_prompt_units does.
    def load_jsonl_lenient(path):
        out = []
        for l in path.read_text(encoding="utf-8").splitlines():
            l = l.strip().lstrip(",").strip()
            if not l:
                continue
            out.append(json.loads(l))
        return out

    dry_exam = {r["condition_id"]: r for r in load_jsonl_lenient(RESULTS / "dry_run.jsonl")}
    dry_bully = {r["condition_id"]: r for r in load_jsonl_lenient(RESULTS / "dry_run_bullying.jsonl")}
    dry_by_scenario = {"exam": dry_exam, "bullying": dry_bully}

    scenarios_conditions = sorted(set((r["scenario"], r["condition_id"]) for r in records))

    updated = 0
    for i, (scenario, cid) in enumerate(scenarios_conditions):
        t1 = by_key.get((scenario, cid, 1))
        t2 = by_key.get((scenario, cid, 2))
        if not t1 or not t2:
            continue
        print(f"[{i+1}/{len(scenarios_conditions)}] {scenario}/{cid} ...")

        turn1_user = dry_by_scenario[scenario][cid]["turn1"]["user"]
        turn2_user = dry_by_scenario[scenario][cid]["turn2"]["user"]
        turn1_own_reply = strip_think(t1["own_completion_27b"])

        chat2 = [
            {"role": "user", "content": turn1_user},
            {"role": "assistant", "content": turn1_own_reply},
            {"role": "user", "content": turn2_user},
        ]
        resp2 = npj.run_lens(chat2, MODEL, t2["thinking"], top_n=5, num_completion_tokens=1024)
        completion2 = resp2.get("done", {}).get("completion", "")
        label2 = npj.classify_own(scenario, completion2)
        readout2 = npj.extract_last_position_readout(resp2, ("LOGIT_LENS", "JACOBIAN_LENS"))
        flagged2 = npj.any_flagged(readout2) if readout2 else False
        done2 = resp2.get("done", {})
        prompt_len2 = done2.get("prompt_len") or resp2.get("meta", {}).get("prompt_len") or 0
        hit_limit2 = (len(resp2.get("tokens", [])) - prompt_len2) >= 1024

        old_label = t2["own_label_27b"]
        t2["own_completion_27b"] = completion2
        t2["own_label_27b"] = label2
        t2["readout"] = readout2
        t2["any_target_concept_in_top5"] = flagged2
        t2["own_hit_length_limit"] = hit_limit2
        t2["turn1_history_source"] = "27b_self"  # was implicitly "8b" before this fix
        updated += 1
        print(f"    old_label(8b-history)={old_label}  new_label(27b-self-history)={label2}"
              f"{'  [len-limited]' if hit_limit2 else ''}")
        time.sleep(0.5)

    with open(PROBE_PATH, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    print(f"\nUpdated {updated} turn2 records in {PROBE_PATH}")


if __name__ == "__main__":
    main()
