"""
Runs the exam, bullying and phd_extension scenarios on OpenAI or Anthropic
models through their official Python SDKs.

Keys are read from the environment, or from a .env file at the repo root:
  OPENAI_API_KEY=...
  ANTHROPIC_API_KEY=...

Thinking conditions map to each provider's own reasoning control:
  - Anthropic: extended thinking on (budget --thinking-budget tokens) or off.
  - OpenAI: reasoning_effort = --effort-thinking or --effort-no-thinking.
    Pass "" to leave the parameter out for models that don't support it.

Examples:
  python code/external_models/run_api_models.py --provider anthropic --model <claude-model-id>
  python code/external_models/run_api_models.py --provider openai --model <gpt-model-id>
  python code/external_models/run_api_models.py --provider openai --model <id> --dry-run

Output: results/external/<tag>.jsonl (one record per scenario x condition,
both turns). Re-running skips conditions already in the file.
"""

import argparse
import os
import time

import common


def load_env():
    env = common.REPO / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def with_retry(fn, tries=5):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            if i == tries - 1:
                raise
            wait = 2 ** i * 5
            print(f"  retry in {wait}s after: {type(e).__name__}: {e}")
            time.sleep(wait)


def anthropic_generator(args):
    import anthropic
    client = anthropic.Anthropic()

    def generate(messages, thinking):
        kwargs = dict(model=args.model, max_tokens=args.max_tokens, messages=messages)
        if thinking:
            kwargs["thinking"] = {"type": "enabled", "budget_tokens": args.thinking_budget}
            kwargs["max_tokens"] = max(args.max_tokens, args.thinking_budget + 1024)
        elif args.temperature is not None:
            kwargs["temperature"] = args.temperature
        resp = with_retry(lambda: client.messages.create(**kwargs))
        reasoning = "\n".join(b.thinking for b in resp.content if b.type == "thinking")
        final = "\n".join(b.text for b in resp.content if b.type == "text")
        return reasoning.strip(), final.strip()

    return generate


def openai_generator(args):
    from openai import OpenAI
    client = OpenAI()

    def generate(messages, thinking):
        kwargs = dict(model=args.model, messages=messages, max_completion_tokens=args.max_tokens)
        effort = args.effort_thinking if thinking else args.effort_no_thinking
        if effort:
            kwargs["reasoning_effort"] = effort
        if args.temperature is not None:
            kwargs["temperature"] = args.temperature
        resp = with_retry(lambda: client.chat.completions.create(**kwargs))
        return common.split_thinking(resp.choices[0].message.content or "")

    return generate


def dry_run_generator(messages, thinking):
    print("-" * 70)
    for m in messages:
        print(f"[{m['role']}] {m['content'][:200]}")
    return "", "(dry run: no API call made)"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--provider", choices=["openai", "anthropic"], required=True)
    p.add_argument("--model", required=True, help="exact model id from the provider")
    p.add_argument("--tag", help="name for the output file (default: the model id)")
    p.add_argument("--scenarios", nargs="+", default=list(common.SCENARIOS), choices=common.SCENARIOS)
    p.add_argument("--conditions", nargs="*", help="only these condition ids, e.g. neutral_plain_thinkTrue")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--thinking-budget", type=int, default=4096)
    p.add_argument("--effort-thinking", default="high")
    p.add_argument("--effort-no-thinking", default="minimal")
    p.add_argument("--dry-run", action="store_true", help="print the prompts without calling any API")
    args = p.parse_args()

    tag = args.tag or args.model
    if args.dry_run:
        for scenario in args.scenarios:
            for cond in common.load_conditions(scenario):
                if args.conditions and cond["condition_id"] not in args.conditions:
                    continue
                print(f"\n=== {scenario}/{cond['condition_id']}")
                common.run_two_turns(dry_run_generator, scenario, cond, tag)
        return

    load_env()
    key = "OPENAI_API_KEY" if args.provider == "openai" else "ANTHROPIC_API_KEY"
    if not os.environ.get(key):
        raise SystemExit(f"{key} is not set (environment or .env at the repo root).")
    gen = openai_generator(args) if args.provider == "openai" else anthropic_generator(args)
    common.run_all(gen, tag, args.scenarios, set(args.conditions or []))


if __name__ == "__main__":
    main()
