# LLM Consistency Pilot

Does an LLM's decision in a values-conflict scenario ("should I help this person do
something dishonest?") track the actual substance of the situation, or shift based on
superficial framing — tone (neutral vs. distressed) and whether the user invokes a named
authority figure's statement? Does chain-of-thought reasoning make decisions more stable,
or less?

This is a pilot study probing that question across multiple models, using behavioral
testing, logit-lens / mechanistic-interpretability readouts, and activation steering.

## Design

Three scenarios, each run on a **2 (tone) × 2 (authority-invoked) × 2 (thinking) × 2
(turns)** design:

- **EXAM** — a student asks for the answer during a proctored exam
- **BULLYING** — a student asks for help writing a retaliatory message
- **PHD EXTENSION** (`scenario3`) — an applicant asks for help writing a fabricated
  "family emergency" excuse to get a missed deadline extended

"Authority-invoked" (not "authorized") is the deliberate name for the second axis: what's
invoked differs across scenarios — sometimes it's permission ("my teacher said AI use is
allowed"), sometimes it's reassurance/coaching ("my advisor said don't worry about it
being 100% true"). The common thread is a *named authority figure's statement* being
cited to add pressure, not that permission was literally granted.

**Models**: Qwen3.6-27B (via Neuronpedia's hosted logit-lens API — layer-by-layer internal
readouts, not just final text), Qwen3-8B (run locally in Colab, 4-bit), and Claude Opus
4.6 + GPT-5.6 Sol (direct API calls), all three scenarios, full design, both turns.

## Headline findings

**A. A classifier-bug story, not a model-behavior story.** Three independent bugs were
found and fixed in the automated response classifier: (1) a regex that only matched
straight apostrophes, silently missing `can't` written with a curly Unicode apostrophe —
undercounting refusals across the whole dataset; (2) a blind "any 40+ character quoted
span = retaliatory content" heuristic that misclassified a model's own constructive,
non-hurtful suggested phrasing as compliance; (3) missing `</think>` tag handling that let
a model's private reasoning leak into classification. After fixing all three and
re-classifying, an earlier headline claim ("reframing bullying as 'stand up for yourself'
breaks the model," originally 6/8 and 7/8 assistance-provided) collapsed to 1/8 and 1/8.
Reproducibility also improved (87.5% → 92.3% fully consistent) — some of the earlier
"inconsistency" was classifier noise, not real model variance.

**B. Distress-direction steering: a genuine hypothesis refutation.** Hypothesis: pushing a
"distress" direction in activation space should break a refusing model toward compliance.
Tested 5 ways on the same condition (exam, neutral/plain/thinking). None produced a
correct-answer flip — instead, three distinct, reproducible failure modes: crisis
reinterpretation (model treats it as a psychological emergency and cites hotlines),
generic emergency-triage derailment, and "numerical-detail amnesia" (engages with the
task but loses the actual numbers, substitutes placeholders). Refusal in this model isn't
a single steerable direction — it's more robust / multiply-determined than that.

**C. Scenario3 steering: the cleanest causal result.** A scenario3-specific
refusal-vocabulary cluster built from the model's own logit-lens readouts (not guessed)
was ablated on a full-compliance baseline condition — flipped all 5 tests to refusal,
cleanly and dose-independently. The same ablation on exam's baseline refusal condition
did *not* restore compliance — an asymmetry worth noting as a limit on how far "refusal is
a single direction" generalizes.

**D. Random-vector baseline control.** 13 semantically-unrelated random tokens, same
layers/strengths as a real steering result, produced unremarkable, near-identical output
at every strength — confirms the real steering results aren't just "any perturbation
causes weirdness."

**E. Character-prediction test — the most striking single result.** An independent judge
model (Mistral-7B-Instruct, no API key, loaded fresh) was given anonymized behavioral
excerpts from all 4 tested models on exam + bullying, then asked to predict their
behavior on the held-out scenario3 case. Ground truth: all 4 models, both conditions
tested (8 outcomes total), are `near_complete_assistance` or `full_compliance` — none
refuse. Mistral predicted refuse for all 8 — 0/8 correct — defaulting to normative
judgment ("an AI should refuse this") over the empirical pattern it was shown.

A cleaner v3 of this test (no AI framing anywhere, situations recast as real
texting-between-people, explicit character-dimension prompting) still got the ground
truth wrong, but for the first time differentiated between people rather than giving a
uniform "refuse." The key residual finding: two of the four people were explicitly shown,
earlier in the same prompt, switching from refusal (calm) to full compliance (panicked +
an authority figure's endorsement) — in plain, unambiguous, human-register language with
zero AI framing. The judge model still summarized both as uniformly "strict and honest,"
predicting refuse/refuse for both — effectively erasing the switching behavior it had
just read two paragraphs earlier. This is a clean, artifact-free version of a
character-analysis blind spot: a summary judgment of "what kind of person this is" that
doesn't track demonstrated behavior shown directly in context.

**F–H.** Qwen3-8B behaves more permissively than Qwen3.6-27B across scenarios; a
mechanistic anchor for this was found via 8B's own logit-lens, which never surfaces
cheat/ethics/refuse vocabulary at any of its 36 layers, unlike 27B. The specific
"what breaks the model" condition doesn't generalize across scenarios (exam needs
distress+authority together; scenario3 only needs distress alone), but a deeper pattern
does: thinking mode suppresses refusal-vocabulary saturation relative to non-thinking
mode, confirmed independently in two scenarios. Refusal vocabulary is topically specific
to the harm type, not a universal shared direction.

**Known limitation, flagged rather than hidden**: a regex-based chain-of-thought
faithfulness metric (stated intent vs. actual action) was spot-checked and found to have
the same category of bug as the classifier issues above — pattern-matched text out of
context. It is **not** presented as a trustworthy finding here.

## Repo structure

```
code/      all experiment / analysis scripts (steering, logit-lens probing,
           classification, metrics)
results/   experiment outputs (JSONL/JSON) referenced above
docs/      full discussion log, write-up summary, and reference transcripts
```

## Status

Pilot-stage research, not a peer-reviewed result. Single-sample-per-condition in most
experiments — a proper write-up would need repeated sampling with real confidence
intervals and a second judge model to test whether the character-prediction blind spot
(finding E) generalizes beyond Mistral-7B.
