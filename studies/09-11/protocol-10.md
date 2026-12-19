# Cache accuracy, calibration and throughput on Qwen3-30B-A3B

## Frozen evaluation plan

This is an inference experiment on Qwen3-30B-A3B-Instruct-2507 with BF16 weights at revision 0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe. It uses private RTX PRO 6000 Blackwell 96 GB jobs. No training or weight changes are part of the experiment.

The tests cover all 10,042 rows of [HellaSwag validation](https://huggingface.co/datasets/Rowan/hellaswag/tree/218ec52e09a7e7462a5400043bb9a69a41d06b76), 20,006 rows of [SWAG regular validation](https://huggingface.co/datasets/allenai/swag/tree/dc48148372b3853a9c7bae7bb06c161b46d8364a) and 4,934 rows of [RACE all test](https://huggingface.co/datasets/ehovy/race/tree/2fec9fd81f1dc971569a9b729c43f2f0e6436637). These data serve only for evaluation. This experiment uses zero-shot direct choice. The native prompt is followed by the two fixed tokens encoding "Answer:". The largest of the four valid letter logits after that prefix determines the prediction. Ties go to the first option in display order. Also report the sensitivity to sharing credit among all highest-scoring options. Study 9 stays outside these estimates.

Use the same grouped inputs and cache budget for every compressed arm. Rotate the five arms through all positions in five consecutive batches and reverse the cycle for the next five. The policies are as follows.

- Native stores BF16 throughout.
- Fixed retains BF16 on layers 3, 9, 15, 21, 27, 33, 39 and 45.
- Guided retains the eight previously selected layers 1, 3, 5, 7, 16, 18, 29 and 30.
- Output protects the eight highest-ranked layers by mean Jensen-Shannon divergence in answer probabilities after isolated INT8 perturbation.
- Joint adds the rank of the resulting expert-set changes to the divergence rank. Both components use midranks. Larger divergence then lower layer index resolve ties.

Output and Joint use the same 32 original calibration prompts with no answer keys, each layer perturbed separately. Each quality job repeats the calibration before scoring. Report the resulting selections. If they differ, describe results for the calibration procedure and avoid claiming one fixed selection. Across all compressed arms, 40 prompt layers use INT8 keys and values with separate FP16 scales and all appends stay in BF16. Check equal prefill hashes and cache storage within every matched batch. Preserve any failure. No partial run can satisfy the joint quality criteria.

## Accuracy decisions made before inference

The primary target is the micro-average of the 34,982 specified test rows. A result on this mix does not imply the same result on each suite or on unseen distributions. Report suites separately. The sources overlap. Group all rows sharing an original source or a normalized stem into connected components, joining common ActivityNet IDs across HellaSwag and SWAG, grouping movie clips by title prefix, and grouping RACE questions by normalized article text. Fold case and collapse whitespace in stems. As a sensitivity check, keep only the first row per stem in HellaSwag, SWAG, RACE and original index order.

Use paired differences in correctness, measured in percentage points. For n paired rows and G independent clusters, sum the centered differences within each cluster. The standard error equals the square root of the sum of squared cluster totals times G/(G-1), divided by n. Use the normal approximation and report the 90% and 95% intervals. Treat a zero variance or fewer than two clusters as inconclusive. The model assumes independent source clusters and fixed weights, prompts, device and implementation.

1. For the original Guided policy versus Native, apply two one-sided equivalence tests at 5%. The entire paired 90% interval must fall strictly inside ±0.25 percentage points, which allows at most one net answer per 400 on average at the margin. This is a proposed engineering tolerance selected before these runs. Report ±0.10 and ±0.50 as sensitivity analyses. Equivalence concerns average direct-choice accuracy only.
2. After passing equivalence, test two routing claims with one-sided level 0.025 each. The 95% lower confidence limit must be positive for Guided minus Fixed to claim that the original calibration improves accuracy. To credit adding routing to output calibration, Joint must beat both Output and Fixed by that same criterion. Report the two contrasts separately and explicitly flag identical layer selections. No superiority declaration based only on internal expert-set changes, conditional log loss or an isolated subset.
3. Report changes versus Native in both directions. Track conditional negative log probability for the key, ties, routing and memory as supporting measures. Failure to establish equivalence does not prove a loss, and failure to establish superiority does not prove equality.

## Speed decisions

Use a separate job on the original eight inventory prompts at each length, batch one. Compare Native, previous Guided, optimized Guided and Native using the same projection graphs. Use two balanced rounds at 32,736 prompt tokens and one round at 8,192. Use 31 forced steps, the median of three matched continuation times per row, and one measured prefill including conversion. Report aggregate decode and combined throughput ratios from total elapsed time, along with paired uncertainty grouped by original prompt. Report graph setup costs and any correctness or routing mismatch.

The main target is at least 40% KV reduction before and after the appends, native correct count, unchanged outputs and routing versus the prior implementation, and at least native aggregate speed including prefill and for decoding at 32K. Check graph-optimized BF16 separately. Distinguish a point estimate reaching parity from statistically supported parity. A positive point estimate with an interval spanning a slowdown remains uncertain. Do not extrapolate to other workloads.

Stephane LEOPOLD and AI assisted
