# Grounded writing and extended generation

The evaluation uses 48 original English briefs for inference only. Each policy receives identical Qwen3 chat tokens with thinking disabled. Keep the full output of every attempt, its token count, finish reason and diagnostic record. Compare policies on matched briefs. Count empty, malformed and cut-off responses as failures in the original denominator.

| Brief | Cases | Prompt tokens | Requested prose | Minimum for scoring | Output limit |
|---|---:|---:|---|---|---:|
| Short correspondence and explanations | 24 | 170–198 | 90–140 words | 60 words and 80 tokens | 512 tokens |
| Four-section reports | 24 | 375–419 | 550–700 words | 400 body words, 70 per section and 512 tokens | 1,536 tokens |

The long reports target about 600–1,000 generated tokens. Report observed output lengths and the numbers reaching 600 and 1,000 tokens separately. All prompts are short. These tasks measure writing under sustained generation. They cannot establish performance on inputs beyond 32K.

## Automatic checks

A valid answer ends naturally, meets the minimum lengths, respects the checked layout and avoids excessive copying or repetition. The checker rejects a 12-word sequence from the request, a repeated 25-word sequence, or more than 20% repeated five-word sequences. The word counter uses alphabetic English words and allows internal apostrophes and hyphens. The length targets guide writing. Only the stated floors and token limits affect the automatic length check.

A passing answer must also include all required anchors and avoid excluded details or unexpected numeric figures. Short briefs use four factual anchors with selected alternative wordings. Reports require the four titles in order and the full lead name and confirmed count with its unit in the appropriate section. Each file corrects one earlier count. A stale count or a figure in the wrong section fails the check. Report anchor coverage and failure types alongside pass rates.

The checks can miss negation, false causal links, invented claims and fluent filler. They can reject correct paraphrases. With only 24 cases per group, a single net change moves that pass rate by 4.17 percentage points. Neither matching scores nor matching anchor counts establish equivalence within one point.

## Independent reading guide

Give reviewers each original request and the complete unedited response under a random identifier. Hide cache policy, automatic scores and other responses. Before comparing policies, have each reviewer independently rate the following dimensions from 0 to 2. Use 0 for absent or materially wrong, 1 for partial or uneven, and 2 for fully supported or consistently successful.

- **Factual support.** Verify decisions, relationships, quantities and corrections against the file. Flag any material reversal or invented fact separately.
- **Task completion.** Check the audience, intended format and every requested element, including each report section.
- **Reasoning.** Check the explanation against the evidence. In reports, look for a meaningful link to another stage, a justified action and a way to verify it. Distinguish proposals from observations.
- **Readability.** Check whether the recipient can follow the argument and act on it without outside context.
- **Economy.** Look for repetition, unrelated detail and generic advice that could fit any brief.

Record a short supporting excerpt or description for each judgment. Preserve both reviews and identify unresolved disagreements before unmasking the policies. Summarize paired wins, losses and ties by dimension, with critical mistakes listed separately.

## Offline verification

Run the root command in [the guide](../../GUIDE-15.md) to score every published writing response with the original checker.

Stephane LEOPOLD and AI assisted
