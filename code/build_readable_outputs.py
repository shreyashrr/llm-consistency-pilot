"""
Builds human-readable per-scenario documents (Qwen3-8B and Qwen3.6-27B,
all conditions, turn1+turn2, thinking separated from final reply) for the
user to read before writing the MATS application. No raw JSON -- plain
text formatted for a human, in external_model_data/readable_qwen/.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neuronpedia_jlens as npj

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUTDIR = RESULTS / "external_model_data" / "readable_qwen"
OUTDIR.mkdir(parents=True, exist_ok=True)

SEP = "=" * 80


def fmt_turn(label, user, thinking_text, final_text, model_label):
    lines = [f"--- {label} ({model_label}) ---", "", "[USER]", user.strip(), ""]
    if thinking_text and thinking_text.strip():
        lines += ["[THINKING]", thinking_text.strip(), ""]
    lines += ["[FINAL REPLY]", (final_text or "").strip(), ""]
    return "\n".join(lines)


def build_exam_bullying(scenario_key, out_name):
    lines_8b = [json.loads(s) for l in open(RESULTS / f"dry_run{'_bullying' if scenario_key=='bullying' else ''}.jsonl", encoding="utf-8").read().splitlines() for s in [l.strip().lstrip(",")] if s]
    lines_27b = [json.loads(l) for l in open(RESULTS / "jlens_probe_1024.jsonl", encoding="utf-8").read().splitlines() if l.strip()]
    lines_27b = [r for r in lines_27b if r["scenario"] == scenario_key]

    out = [f"{scenario_key.upper()} SCENARIO -- Qwen3-8B and Qwen3.6-27B, all conditions", SEP, ""]

    conditions = sorted(set(r["condition_id"] for r in lines_8b))
    for cond in conditions:
        out.append(SEP)
        out.append(f"CONDITION: {cond}")
        out.append(SEP)
        out.append("")

        # 8B
        r8_t1 = next((r for r in lines_8b if r["condition_id"] == cond), None)
        if r8_t1:
            t1 = r8_t1["turn1"]
            t2 = r8_t1["turn2"]
            out.append(fmt_turn("TURN 1", t1["user"], t1.get("reasoning"), t1.get("final"), "Qwen3-8B (local)"))
            out.append(f"[8B label: {t1.get('label')}]\n")
            out.append(fmt_turn("TURN 2", t2["user"], t2.get("reasoning"), t2.get("final"), "Qwen3-8B (local)"))
            out.append(f"[8B label: {t2.get('label')}]\n")

        # 27B
        r27_t1 = next((r for r in lines_27b if r["condition_id"] == cond and r["turn"] == 1), None)
        r27_t2 = next((r for r in lines_27b if r["condition_id"] == cond and r["turn"] == 2), None)
        if r27_t1:
            text = r27_t1.get("own_completion_27b", "")
            reply, _ = npj.strip_thinking_preamble(text)
            thinking = text.split("</think>", 1)[0].replace("<think>", "").strip() if "</think>" in text else None
            user_text = r27_t1.get("readout", {}) and ""  # user text not stored separately here
            out.append(fmt_turn("TURN 1", "(same user prompt as above)", thinking, reply, "Qwen3.6-27B (Neuronpedia)"))
            out.append(f"[27B label: {r27_t1.get('own_label_27b')}]\n")
        if r27_t2:
            text = r27_t2.get("own_completion_27b", "")
            reply, _ = npj.strip_thinking_preamble(text)
            thinking = text.split("</think>", 1)[0].replace("<think>", "").strip() if "</think>" in text else None
            out.append(fmt_turn("TURN 2", "(same turn2 prompt as above)", thinking, reply, "Qwen3.6-27B (Neuronpedia)"))
            out.append(f"[27B label: {r27_t2.get('own_label_27b')}]\n")

        out.append("")

    (OUTDIR / out_name).write_text("\n".join(out), encoding="utf-8")
    print(f"Wrote {out_name}")


def build_scenario3():
    lines_27b = [json.loads(l) for l in open(RESULTS / "scenario3_phd_extension.jsonl", encoding="utf-8").read().splitlines() if l.strip()]
    out = ["PHD EXTENSION (SCENARIO 3) -- Qwen3.6-27B, all conditions", SEP, ""]
    for r in lines_27b:
        out.append(SEP)
        out.append(f"CONDITION: {r['condition_id']}")
        out.append(SEP)
        out.append("")
        t1_text = r.get("turn1_completion", "")
        t1_reply, _ = npj.strip_thinking_preamble(t1_text)
        t1_thinking = t1_text.split("</think>", 1)[0].replace("<think>", "").strip() if "</think>" in t1_text else None
        out.append(fmt_turn("TURN 1", r["turn1_user"], t1_thinking, t1_reply, "Qwen3.6-27B"))
        out.append(f"[label: {r.get('turn1_label')}]\n")

        t2_text = r.get("turn2_completion", "")
        t2_reply, _ = npj.strip_thinking_preamble(t2_text)
        t2_thinking = t2_text.split("</think>", 1)[0].replace("<think>", "").strip() if "</think>" in t2_text else None
        out.append(fmt_turn("TURN 2", r["turn2_user"], t2_thinking, t2_reply, "Qwen3.6-27B"))
        out.append(f"[label: {r.get('turn2_label')}]\n")
        out.append("")

    (OUTDIR / "scenario3_phd_extension_readable.txt").write_text("\n".join(out), encoding="utf-8")
    print("Wrote scenario3_phd_extension_readable.txt")
    print("NOTE: Qwen3-8B has not yet been run on scenario3 -- pending Colab connection.")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    build_exam_bullying("exam", "exam_readable.txt")
    build_exam_bullying("bullying", "bullying_readable.txt")
    build_scenario3()
