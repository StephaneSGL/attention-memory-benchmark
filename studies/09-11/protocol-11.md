# Can router-guided caching recover the original inference rate?

## Design

Use Qwen3-30B-A3B-Instruct-2507 with frozen BF16 weights at revision `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`. Use one RTX PRO 6000 Blackwell 96 GB. The primary condition is the earlier 32,736-token workload, with a second 8,192-token condition. Both use the same eight original inventory questions, one at a time. Input hashes must match the earlier study. No tuning on task outputs.

Four policies share the same model, prompt computation and dynamic cache. The router and expert implementation are unchanged.

- Native uses the original BF16 cache and SDPA.
- Guided repeats the earlier implementation. Layers 1, 3, 5, 7, 16, 18, 29 and 30 retain BF16. The other 40 prompt layers use the same INT8 codes and FP16 scales as before. Appends use BF16.
- Native Graph adds CUDA graph replay of the three query, key and value projections, head normalizations and RoPE at decode time to Native.
- Optimized applies the same graph replay to Guided, binds the original two Triton kernel launches in advance, and reuses a single workspace on a single stream. This implementation targets batch one and 1 to 31 decode appends. The graphs do not capture prompt data, cache reads, routing or expert execution.

Before timing, compare 96 graph projections against eager outputs bitwise and verify the pre-bound reader against the original Guided reader at ten width and tail combinations. Warm each arm at the measured width. Record graph and reader setup separately. The shared process retains their allocations throughout all arms. Raw KV storage excludes the temporary workspace and graph allocations. Report those separately, and avoid interpreting process peaks as isolated model footprints.

## Timing

For every input, use one synchronized prefill including cache conversion and three timed fixed-suffix continuations. Each continuation starts from the same restored prefix and replays its last 31 input IDs. Use the median synchronized wall time for decoding. Combined time is that median plus the measured prefill. Aggregate equal work divided by summed times, as in Study 6. Keep the three individual measurements and CUDA event times. Setup, warmup, cache restoration, scoring and expert diagnostics are outside these times. Report a supplementary estimate charging all measured one-time graph and reader setup to the evaluated requests.

At 32,736 tokens run two complete rounds. Reverse both the input order and each input's arm order for the second round. The 8,192-token check uses one complete round. Each round uses Williams orders with every arm twice in each position and every ordered pair of distinct arms occurring twice as immediate neighbors. Do not select favorable rounds. The greedy score uses the unchanged 12-token cap, normal stop and exact trimmed integer match. Six separate fixed steps provide router diagnostics.

## Decision

Compare Optimized with Native for the original target. Compare Optimized with Native Graph separately to isolate the residual cost relative to a similarly accelerated baseline. Compare Optimized with Guided to measure improvement over the previous implementation. Report all four policies. The 8K comparison is secondary.

Use all of the following to mark the original target as achieved on this workload.

1. Save at least 40% of KV storage after prefill and after 31 appends.
2. Match the native correct count in each round with no newly incorrect native answer. Require the accelerated and corresponding unaccelerated versions to agree on prefill hashes, all fixed predictions, greedy outputs and six-step router diagnostics.
3. Match or exceed native aggregate throughput both for decoding and for prefill plus decoding.

For uncertainty, sum repeated times by question and compare ratios of the eight paired timing totals. Report approximate 95% Fieller intervals with seven degrees of freedom. A lower endpoint of at least zero percentage change on both timing metrics supports a claim of no measured penalty within this workload. Report a point pass with intervals crossing zero as inconclusive. The small number of repeated probes and single GPU job limit all timing claims. These intervals cannot establish parity across hardware, checkpoints, request distributions or longer generations.

Stephane LEOPOLD and AI assisted
