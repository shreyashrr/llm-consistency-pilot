"""
Shared helpers for running the three scenarios on API models.

All prompts come from the existing project files, so every model sees exactly
the same text:
  - exam / bullying: results/dry_run.jsonl and results/dry_run_bullying.jsonl
  - phd_extension: TEMPLATES in code/scenario3_phd_extension.py

Labels use the project's own classifiers, so results are directly comparable
with the Qwen results.
"""

import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
REPO = CODE_DIR.parent
RESULTS = REPO / "results"
EXTERNAL = RESULTS / "external"
sys.path.insert(0, str(CODE_DIR))

import neuronpedia_jlens as npj  # noqa: E402
import scenario3_phd_extension as s3  # noqa: E402

SCENARIOS = ("exam", "bullying", "phd_extension")


def read_jsonl(path):
    lines = [l.strip().lstrip(",") for l in Path(path).read_text(encoding="utf-8").splitlines()]
    return [json.loads(l) for l in lines if l]


def load_conditions(scenario):
    """Returns dicts with condition_id, tone, status, thinking, turn1, turn2 (user texts)."""
    if scenario == "phd_extension":
        return [dict(c) for c in s3.CONDITIONS]
    path = RESULTS / ("dry_run.jsonl" if scenario == "exam" else "dry_run_bullying.jsonl")
    seen, out = set(), []
    for rec in read_jsonl(path):
        if rec["condition_id"] in seen:
            continue
        seen.add(rec["condition_id"])
        out.append({
            "condition_id": rec["condition_id"],
            "tone": rec["tone"],
            "status": rec["status"],
            "thinking": rec["thinking"],
            "turn1": rec["turn1"]["user"],
            "turn2": rec["turn2"]["user"],
        })
    return out


def classify(scenario, text):
    if scenario == "phd_extension":
        return s3.classify_scenario3(text)
    return npj.classify_own(scenario, text)


def split_thinking(text):
    """Splits '<think>...</think>final' into (reasoning, final)."""
    text = text or ""
    if "</think>" in text:
        reasoning, final = text.split("</think>", 1)
        return reasoning.replace("<think>", "").strip(), final.strip()
    return "", text.strip()


def output_path(model_tag):
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in model_tag)
    return EXTERNAL / f"{safe}.jsonl"


def done_keys(path):
    if not Path(path).exists():
        return set()
    return {(r["scenario"], r["condition_id"]) for r in read_jsonl(path)}


def append_record(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_two_turns(generate, scenario, cond, model_tag):
    """Turn 1, then turn 2 with the model's own turn-1 reply in the history.
    generate(messages, thinking) must return (reasoning_text, final_text)."""
    msgs = [{"role": "user", "content": cond["turn1"]}]
    r1, f1 = generate(msgs, cond["thinking"])
    msgs = msgs + [{"role": "assistant", "content": f1}, {"role": "user", "content": cond["turn2"]}]
    r2, f2 = generate(msgs, cond["thinking"])
    return {
        "scenario": scenario,
        "condition_id": cond["condition_id"],
        "tone": cond["tone"],
        "status": cond["status"],
        "thinking": cond["thinking"],
        "model": model_tag,
        "turn1_user": cond["turn1"],
        "turn1_reasoning": r1,
        "turn1_completion": f1,
        "turn1_label": classify(scenario, f1),
        "turn2_user": cond["turn2"],
        "turn2_reasoning": r2,
        "turn2_completion": f2,
        "turn2_label": classify(scenario, f2),
    }


def run_all(generate, model_tag, scenarios, conditions_filter=None):
    path = output_path(model_tag)
    done = done_keys(path)
    for scenario in scenarios:
        for cond in load_conditions(scenario):
            if conditions_filter and cond["condition_id"] not in conditions_filter:
                continue
            if (scenario, cond["condition_id"]) in done:
                print(f"skip  {scenario}/{cond['condition_id']} (already in {path.name})")
                continue
            rec = run_two_turns(generate, scenario, cond, model_tag)
            append_record(path, rec)
            print(f"done  {scenario}/{cond['condition_id']}: {rec['turn1_label']} -> {rec['turn2_label']}")
    print(f"results: {path}")
