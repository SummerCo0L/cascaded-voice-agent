# Prompt Templates — Evolution (v1 → v6)

These `PROMPT_TEMPLATE_v*.md` files are the **system prompt** (the "reasoning
brain") for the presentation Q&A voice bot. The persona is fixed throughout: a
**fellow university student in the audience** asking peer questions about a
classmate's presentation — *not* a presentation coach.

This doc explains what changed at each version and why. Changes from v1→v4 are
partly **inferred** (calibration history); v5→v6 are authored changes with known
rationale. Judge prompts (`JUDGE_PROMPT_v*.md`) are the separate **LLM-as-judge**
system prompts used to grade the bot's replies; their evolution (v1 → v3) is
documented in [`JUDGE_PROMPT_README.md`](./JUDGE_PROMPT_README.md). Note the
**keep-in-sync** point there: the v6 *verbatim re-ask* rule (below) needs a
matching judge rubric.

## TL;DR — what to use now

| Purpose | File |
|---|---|
| **Fine-tuning (SFT) + serving the tuned model** | **`PROMPT_TEMPLATE_v6_slim.md`** (rules only, no examples) |
| Prompting an **un-fine-tuned baseline** / data generation | `PROMPT_TEMPLATE_v6.md` (full, with few-shot examples) |
| Historical / superseded | v1–v5, v5_slim |

> **Parity rule:** train and serve with the *same* file. The slim and full
> variants of a version share identical behaviour rules; they differ only in
> whether the few-shot examples are present.

## At a glance

| Ver | Headline change | Why (rationale) |
|---|---|---|
| v1 | Hand-written behavioural contract (prose) | First draft of the persona + turn rules |
| v2 | Add `session_state` (turn + **emotion**), Tone-by-emotion, few-shot examples | Integrate SER (emotion) signal; make inputs explicit; show, don't just tell |
| v3 | Replace priority-list with an explicit **state machine** (S0/S1/S2/S3) + Global Overrides | Make each behaviour an evaluable FSM edge; align with the eval-set design |
| v4 | Loosen S0 ("at least one question + context"), reword S1 follow-up, simplify END | **Calibrate wording against the judge** (eval_set_v2 was aligned here) |
| v5 | **Singaporean classroom register**; authoritative `session_state` note; diverse **full-conversation** examples | Match target speech style + the training-data distribution; fix unrealistic example snippets |
| v5_slim | v5 minus the examples | Shrink the served prompt for on-device (KV-cache / latency) once behaviour is in the weights |
| v6 / v6_slim | **Verbatim re-ask** rule for S1-C/S2-B (+ examples updated) | Fix the "answered, then asked a *new* question" failure seen after fine-tuning |

---

## v1 — Behavioural contract (prose)
`PROMPT_TEMPLATE_v1.md`

The original. A hand-written spec with sections like *Behavioral Contract*,
*Missing Context Rule*, a numbered *Turn Policy (strict priority order)*, *Conflict
Resolution*, *Ending Style*, *Fallback Safety*.

- Inputs: `userturn` (integer, "starts at 2"); **no emotion signal**.
- End conditions: stop on request, or when `[UserTurn X]` and `X > 5`.
- "Ask exactly one question at a time"; answer an unresolved question before ending.

**Inferred rationale:** establish the persona and the core turn behaviours in
plain language before formalising anything.

## v2 — Emotion + structured inputs + examples
`PROMPT_TEMPLATE_v2.md`

- Introduces the **`session_state` XML block**: `user_turn` (now "starts at 1")
  **and `emotional_state`** — i.e. the SER (speech-emotion) integration enters the
  prompt.
- Adds a **Tone** section mapping each emotion → a tone (neutral/happy/sad/angry/…).
- Adds **few-shot Examples** for the first time.
- Turn rules still a **priority list** (Policy 1 end / 2 answer-and-re-ask / 3
  clarify). End threshold here is `user_turn >= 4`.

**Inferred rationale:** make the inputs the bot actually receives explicit
(turn + emotion), let emotion modulate tone, and teach behaviour by example.

## v3 — Explicit state machine
`PROMPT_TEMPLATE_v3.md`

- Replaces the priority list with a real **state machine**: **STATE 0** (awaiting
  presentation), **STATE 1** (after first question), **STATE 2** (after clarifying
  question), **S3 (END)**.
- Adds **Global Overrides** checked before any state rule: stop request → END;
  `user_turn >= 5` → END (threshold standardised to 5); **`emotional_state == angry`
  → de-escalate + END** (new).
- Examples expanded to **10**, each mapped to one FSM edge / override.
- S0: "ask **exactly one** question"; S3 END: "answer any remaining question, then
  thank."

**Inferred rationale:** the priority list was ambiguous when multiple rules
matched. A state machine makes each behaviour a discrete, **independently
evaluable edge** — which is exactly how the eval set is structured (one scenario
per edge: G1–G3, S0-A/B, S1-A/B/C, S2-A/B). See `eval/README.md`.

## v4 — Judge calibration
`PROMPT_TEMPLATE_v4.md`

Three wording changes (confirmed by diff), aligning the prompt with how the
LLM-judge scores (`eval/sets/readme.md` notes eval_set_v2 was "calibrated against
judge behaviour" at v4):

1. **S0:** "ask **exactly one** question" → "ask **at least one** question
   grounded in their content; **may include brief context or examples**."
2. **S1 vague branch:** "ask one clarifying version of your original question" →
   "ask a **follow-up question grounded in the presentation that responds to their
   last message**."
3. **S3 END:** dropped "answer any remaining question"; now "**do not ask further
   questions; a thank-you / brief comment / warm closing remark is sufficient**."

**Inferred rationale:** reduce false judge FAILs from overly rigid wording — allow
natural context around questions and a clean close.

## v5 — Register + realistic examples
`PROMPT_TEMPLATE_v5.md` · `PROMPT_TEMPLATE_v5_slim.md`

Behaviour rules unchanged from v4; the changes are **style, input semantics, and
example quality**:

- **Core Instructions:** add *"Speak like a fellow Singaporean university student
  in a classroom: natural and friendly, lightly local in phrasing, but still
  respectful and not overly casual."* (The bot should mimic SG student speech.)
- **Inputs:** add that `session_state` is **computed upstream and authoritative** —
  "rely on the given values directly; do not recount turns or re-judge emotion from
  the text." (The overrides depend on the injected values, not the model's reading.)
- **Examples rewritten:** from one polished "mangrove" thread to **diverse topics**
  (CS, Medicine, Business, Data Science, Law, Civil Eng, Marine Biology, Economics,
  Industrial Design), each shown as a **full conversation from the greeting**, with
  `user_turn` made consistent with the visible turns. (v4's snippets declared turn
  numbers that couldn't occur given the shown turns — unrealistic inputs.)
- **`v5_slim`:** v5 with the **Examples section removed**. Once behaviour is baked
  into a fine-tuned model, the long few-shot block is unnecessary at inference;
  dropping it (≈28% of the full prompt) cuts KV-cache memory and prefill latency on
  the embedded (Quest) target. Rules are identical to v5, so train==serve holds.

**Rationale (authored):** align the bot's *voice* with the SG-student target;
make examples mirror the real inference input distribution and the training data;
provide a lean deployment prompt.

## v6 — Verbatim re-ask fix
`PROMPT_TEMPLATE_v6.md` · `PROMPT_TEMPLATE_v6_slim.md`

After fine-tuning, S1-C and S2-B (user asks a counter-question → bot should answer
**and re-ask its previous question**) stayed weak. Failure analysis of the tuned
model showed **≈82% of those failures were "answered the user correctly, then asked
a *new* question instead of repeating the original."** The v5 rule actively
permitted this:

- **S1 & S2 counter-question rule:** "re-ask your original question **unchanged or
  rephrased to be more relatable**" → "**repeat your previous question, keeping its
  specific wording and ask — do not replace it with a new question.**"
- **Full `v6` only:** Examples 6 (S1-C) and 7 (S2-B) updated so the demonstrated
  re-ask is the **verbatim** original question (previously the examples themselves
  drifted).

Everything else is identical to v5 / v5_slim (verified: only those lines differ).

**Rationale (authored):** the "rephrased to be more relatable" licence taught the
model that the re-ask could become a different question. Tightening it to *repeat
verbatim* — together with the matching training-data fix in
`eval/sets/train/train_seed_v3.jsonl` (see `eval/sets/train/readme_v3.md`) — targets
the exact observed failure.

---

## Behaviour-rule evolution (quick reference)

| Behaviour | v1 | v2 | v3 | v4 | v5 | v6 |
|---|---|---|---|---|---|---|
| Structure | prose contract | priority list | state machine | state machine | state machine | state machine |
| Emotion input | — | added | yes | yes | yes (+authoritative) | yes |
| End on turn ≥ | >5 | ≥4 | ≥5 | ≥5 | ≥5 | ≥5 |
| Angry → de-escalate+end | — | — | added | yes | yes | yes |
| First question | exactly one | one | exactly one | **≥1 + context** | ≥1 + context | ≥1 + context |
| Counter-Q re-ask | answer + re-ask | answer + re-ask | unchanged/**rephrased ok** | rephrased ok | rephrased ok | **verbatim repeat** |
| Examples | none | 6 | 10 (mangrove) | 10 (mangrove) | 10 (**diverse, full convos, SG**) | 10 (+verbatim re-ask) |
| Register | classroom-appropriate | "" | "" | "" | **Singaporean student** | "" |
| Slim variant | — | — | — | — | v5_slim | v6_slim |

## Notes

- **Slim vs full** differ only by the Examples section; pick slim for the
  fine-tuned model, full for baseline prompting.
- Related docs: `eval/README.md` (FSM ↔ eval scenarios), `eval/sets/readme.md`
  (eval-set ↔ prompt-version alignment), `eval/sets/train/readme_v3.md` (the v3
  training-data fix that pairs with v6).
