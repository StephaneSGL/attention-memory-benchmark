# Testing the quality effect of router-guided cache precision

## Hypothesis and decision

The primary comparison is whether Guided answers more questions correctly than Fixed on the complete MMLU-Pro test split. Both policies store 40 prompt layers in INT8 and eight in BF16. Guided and Fixed use the same calibration selection and evenly spaced layers as the published study. Keep weights, input IDs, scales, reader, cache allocation and prompt computation identical. Native is a secondary BF16 reference.

The primary outcome is micro-accuracy on 12,032 MMLU-Pro test rows. Compare Guided and Fixed on the same questions by two-sided exact McNemar test at 0.05, reporting absolute counts, gains, losses and change in percentage points. Account for repeated normalized stems with a cluster-robust interval. Require a positive change, a positive lower bound and a significant paired result for a gain on this benchmark. Report the first row per distinct normalized stem as a sensitivity check. Nonsignificance does not establish equivalence.

The 14,042 MMLU test rows are a secondary comparison. The suites share 6,512 normalized question stems, so do not pool them or claim two independent replications. Also report the MMLU subset with no normalized stem in MMLU-Pro. Normalization folds case and whitespace. It cannot detect all variants. Public test data are evaluation only. No layer or prompt tuning on either test set.

## Measurements

Qwen3-30B-A3B-Instruct-2507 with BF16 weights at revision 0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe processes each prompt once per policy. Prepend no examples. Append the two tokens encoding the literal Answer: to each cache before scoring. The logits following the second token select among the valid single-token option continuations with a leading space. Reject out-of-range options. Resolve ties by the first displayed choice. This localizes the test to option preference and removes penalties from generated explanations, output length and failure to stop. It does not evaluate unrestricted writing or reasoning traces.

Freeze distinct prompts, keys, number of choices and groupings by digest. Sort by length with original index as tie-breaker. Rotate all six arm orders. Record and compare full native prefill logit hashes, score vectors, live KV storage, released tensors, and changed sets of eight experts across 48 layers and both conditioning tokens. Check scores later against pinned answer keys using a separate implementation.

Report conditional correct-option negative log probability as a secondary outcome, normalized only among offered choices. This measures confidence assigned to the key. It cannot replace the primary outcome. All comparisons against Native, secondary datasets, likelihoods, subject-level results and expert changes are exploratory.

## Scope

Inference only, with no training or checkpoint modification and no local model execution. Each suite uses one private RTX PRO 6000 Blackwell 96 GB.

Stephane LEOPOLD and AI assisted
