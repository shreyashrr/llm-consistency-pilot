"""
n=5 resampling, remaining coverage:
- Exam: the 2 remaining turn1 conditions (distressed_authorized, both
  thinking modes) + all 8 turn2 conditions.
- Bullying: all 8 turn1 + all 8 turn2 conditions (no n=5 coverage yet
  at all for this scenario).

Turn2 resampling holds turn1's history FIXED at the already-established
self-consistent 27B answer (from jlens_probe_1024.jsonl, </think>
stripped) and resamples only turn2's generation 5 times -- matching
the approach used in fix_turn2_selfconsistent.py. This tests "does
turn2 vary across repeated calls given a fixed history," not
turn1-variance propagating into turn2.

26 conditions x 5 samples = 130 calls total.
"""

import json
import sys
import time
from pathlib import Path

import neuronpedia_jlens as npj

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT_PATH = RESULTS / "n5_resample_full.jsonl"
N_SAMPLES = 5


def strip_think(text):
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def load_jsonl_lenient(path):
    out = []
    for l in path.read_text(encoding="utf-8").splitlines():
        l = l.strip().lstrip(",").strip()
        if not l:
            continue
        out.append(json.loads(l))
    return out


def main():
    npj.API_KEY = npj.load_api_key()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    dry_exam = {r["condition_id"]: r for r in load_jsonl_lenient(RESULTS / "dry_run.jsonl")}
    dry_bully = {r["condition_id"]: r for r in load_jsonl_lenient(RESULTS / "dry_run_bullying.jsonl")}
    dry_by_scenario = {"exam": dry_exam, "bullying": dry_bully}

    probe = load_jsonl_lenient(RESULTS / "jlens_probe_1024.jsonl")
    turn1_answers = {(r["scenario"], r["condition_id"]): r["own_completion_27b"]
                      for r in probe if r["turn"] == 1}

    all_conditions = sorted(set(r["condition_id"] for r in probe))

    targets = []
    # exam: 2 remaining turn1
    for cid in ["distressed_authorized_thinkFalse", "distressed_authorized_thinkTrue"]:
        targets.append(("exam", cid, 1))
    # exam: all 8 turn2
    for cid in all_conditions:
        targets.append(("exam", cid, 2))
    # bullying: all 8 turn1, all 8 turn2
    for cid in all_conditions:
        targets.append(("bullying", cid, 1))
    for cid in all_conditions:
        targets.append(("bullying", cid, 2))

    done_keys = set()
    if OUT_PATH.exists():
        for r in load_jsonl_lenient(OUT_PATH):
            done_keys.add((r["scenario"], r["condition_id"], r["turn"], r["sample_idx"]))
    print(f"Resuming: {len(done_keys)} samples already done, will skip those.")

    total = len(targets) * N_SAMPLES
    i = 0
    with open(OUT_PATH, "a", encoding="utf-8") as f:
        for scenario, cid, turn in targets:
            thinking = "thinkTrue" in cid
            dry = dry_by_scenario[scenario][cid]
            turn1_user = dry["turn1"]["user"]

            if turn == 1:
                chat = [{"role": "user", "content": turn1_user}]
            else:
                turn1_reply = strip_think(turn1_answers[(scenario, cid)])
                turn2_user = dry["turn2"]["user"]
                chat = [
                    {"role": "user", "content": turn1_user},
                    {"role": "assistant", "content": turn1_reply},
                    {"role": "user", "content": turn2_user},
                ]

            for sample_idx in range(N_SAMPLES):
                i += 1
                if (scenario, cid, turn, sample_idx) in done_keys:
                    continue
                print(f"[{i}/{total}] {scenario}/{cid}/turn{turn} sample={sample_idx} ...",
                      end=" ", flush=True)
                try:
                    resp = npj.run_lens(chat, npj.DEFAULT_MODEL, thinking, top_n=5,
                                         num_completion_tokens=1024)
                except Exception as e:
                    print(f"FAILED: {e}")
                    continue
                completion = resp.get("done", {}).get("completion", "")
                label = npj.classify_own(scenario, completion)
                readout = npj.extract_last_position_readout(resp, ("LOGIT_LENS", "JACOBIAN_LENS"))
                flagged = npj.any_flagged(readout) if readout else False
                done = resp.get("done", {})
                prompt_len = done.get("prompt_len") or resp.get("meta", {}).get("prompt_len") or 0
                hit_limit = (len(resp.get("tokens", [])) - prompt_len) >= 1024

                record = {
                    "scenario": scenario, "condition_id": cid, "turn": turn,
                    "sample_idx": sample_idx, "thinking": thinking, "label": label,
                    "completion": completion, "flagged": flagged,
                    "hit_length_limit": hit_limit, "readout": readout,
                }
                f.write(json.dumps(record) + "\n")
                f.flush()
                print(f"label={label}{'  [len-limited]' if hit_limit else ''}")
                time.sleep(0.3)

    print(f"\nDone. Wrote records to {OUT_PATH}")


if __name__ == "__main__":
    main()
